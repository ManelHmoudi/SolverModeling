"""
Générateur des instances IRP (format du modèle final, voir
docs/model_formulation.md §3 pour la liste et les unités des paramètres).

Série principale : UNE échelle déterministe de taille croissante, 3 à 800 clients.
  - emboîtée : l'instance de n clients contient exactement les clients de toute
    instance plus petite (même position, demande, classe, fenêtre, prix) ;
  - croissante : clients, périodes, camions et demande ne diminuent jamais
    d'une taille à la suivante ;
  - aucune part aléatoire : le client l est défini par son seul indice.
Les petites tailles (3 à 15 clients) servent à la validation exacte avec CPLEX.

Réplicats : instances indépendantes de même taille (graine fixée), avec les
mêmes périodes et le même plancher de flotte que l'instance principale de
cette taille -- data/replicates/instance_{n}_clients_r{r}.json.

Usage :
    python -m scripts.generate_synthetic_instances                    # série principale
    python -m scripts.generate_synthetic_instances --replicates 4 100 200 300
"""
import json
import math
import os
import random
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
REPLICATES_DIR = os.path.join(DATA_DIR, "replicates")

SIZES = ([3, 5, 8, 10, 15, 20, 25, 30, 40]
         + list(range(100, 201, 10))
         + [220, 250, 270, 300, 320, 350, 370, 400, 450, 500, 550, 600, 650, 700, 750, 800])

# Petites instances (validation exacte CPLEX) : les clients 1..N_EXACT ont une
# fenêtre « journée » ; au-delà, matin / après-midi / journée en alternance.
# Avec des fenêtres serrées, f1 n'est plus prouvable par CPLEX dès 10 clients.
N_EXACT = 15
Q_MAX = 150          # unités, plus gros camion utilisé
SPEED = 60           # km/h, identique pour tous les camions (symétrie C17)

# Paramètres communs à toutes les instances (unités : docs/model_formulation.md §3)
CONSTANTS = {
    # temps
    "service_time": 0.25,        # h, service chez un client = chargement au dépôt
    "tau_max": 10.0,             # h, durée maximale d'une tournée (journée d'un chauffeur)
    "c_early": 20.0,             # €/h d'arrivée anticipée (avant l'ouverture de la réception, sans attente)
    "c_late": 40.0,              # €/h de retard (livraison hors horaires : pénalité de service)
    # transport
    "F_veh": 20.0,               # €/tournée lancée
    "c_km": 0.8,                 # €/véhicule-km (retour à vide compris)
    "c_refrig": 3.0,             # €/h, groupe frigorifique
    "c_load": 0.002,             # €/(unité·km)
    # stocks -- coût de possession par période de 15 jours (P_purchase = 5 €)
    "h_cold": 0.12,              # €/(unité·période), froid : ≈ 2,4 × ambiant (entreposage frigorifique BPD)
    "h_ambient": 0.05,           # €/(unité·période), ambiant : 25 %/an × 5 € × 15/365
    "F_order": 50.0,             # €/commande fournisseur
    # stock client (pharmacie / hôpital) : possession 1,5 × dépôt (surface de
    # stockage officinale plus chère par unité qu'un entrepôt central)
    "h_client_cold": 0.18,       # €/(unité·période)
    "h_client_ambient": 0.075,   # €/(unité·période)
    # finance
    "P_purchase": 5.0,           # €/unité
    "L_S": 3,                    # délai client, en périodes
    "L_P": 2,                    # délai fournisseur, en périodes
    # CMEM linéarisé : valeurs véhicule du PRP (Bektas & Laporte 2011 ; Demir, Bektas & Laporte 2012)
    "g": 9.81, "Cr": 0.01, "Cd": 0.7, "A_f": 3.912, "rho": 1.2041, "a": 0.0,
    "w": 6350, "unit_mass": 10, "e_co2": 2.67, "fuel_energy": 36000000,
}

# Fenêtres de réception (fraction de tau_max) : matin, après-midi, journée.
# Le matin et la journée ouvrent à la fin du chargement au dépôt (service_time) :
# un camion parti à 0 h ne peut donc jamais arriver trop tôt chez un client de
# ces fenêtres (sans attente possible, une ouverture plus tardive imposerait
# une pénalité d'avance inévitable aux clients proches du dépôt).
_OPEN = CONSTANTS["service_time"] / CONSTANTS["tau_max"]
WINDOWS = {"matin": (_OPEN, 0.45), "apres_midi": (0.35, 0.80), "journee": (_OPEN, 0.80)}


def periods(n):
    """Nombre de périodes, croissant avec la taille ; toujours > max(L_S, L_P)."""
    for limit, n_T in ((N_EXACT, 4), (25, 5), (100, 6), (300, 7), (550, 8)):
        if n <= limit:
            return n_T
    return 9


def radius(l):
    """Distance au dépôt (km) du l-ième client : croît avec l mais de moins en
    moins vite, pour qu'à 800 clients le plus éloigné reste à ~83 km."""
    return 8.0 * l ** 0.35


# ── Paramètres dérivés ────────────────────────────────────────────────────────

def depot_params(q_lt, cold, n_T, init=2.0, smax=4.0, smin=0.25):
    """Stocks dépôt (initial, max, min) par classe : multiples de la demande
    moyenne d'une période de la classe."""
    avg = {"frigo": 0.0, "nonfrigo": 0.0}
    for key, q in q_lt.items():
        avg["frigo" if cold[key] else "nonfrigo"] += q / n_T
    out = {}
    for c in ("frigo", "nonfrigo"):
        out[f"I_O_init_{c}"] = round(avg[c] * init)
        out[f"I_O_max_{c}"] = round(avg[c] * smax)
        out[f"I_O_min_{c}"] = max(1, round(avg[c] * smin)) if avg[c] > 0 else 0
    return out


def client_capacity(q_lt, cold, clients, T):
    """Capacité de stockage client par classe (fin de période) : la plus grande
    demande d'une période de cette classe, soit une période d'avance au plus
    (réfrigérateur pour le froid, rayonnage pour l'ambiant). 0 si le client
    n'a aucune demande de la classe."""
    out = {"U_client_cold": {}, "U_client_ambient": {}}
    for l in clients:
        for key, is_cold in (("U_client_cold", True), ("U_client_ambient", False)):
            out[key][str(l)] = max([q_lt[f"{l},{t}"] for t in T if bool(cold[f"{l},{t}"]) == is_cold],
                                   default=0)
    return out


def resize_fleet(inst, slack=0.7, max_rounds=8):
    """Flotte dimensionnée sur le TEMPS (tau_max) et pas seulement sur la
    capacité : pour chaque classe et chaque période, la durée totale des
    tournées du plan « livraisons obligatoires seulement » doit tenir dans
    slack × tau_max × (nombre de camions de la classe). On ajoute des camions
    identiques à ceux de la classe jusqu'à ce que ce soit vrai."""
    import numpy as np
    sys.path.insert(0, BASE_DIR)
    from models.parameters import instance_from_dict
    from solvers.nsga3.decoder import n_genes
    from solvers.nsga3.problem import decode_full
    from solvers.nsga3.evaluator import route_duration

    p, sets = inst["parameters"], inst["sets"]
    for _ in range(max_rounds):
        sets_, params_ = instance_from_dict(inst)
        nC, nT = len(sets_["clients"]), len(sets_["T"])
        x = np.zeros(n_genes(sets_))
        x[nC * nT:nC * nT + nC] = 0.5
        rr = decode_full(x, sets_, params_)
        added = False
        for is_cold in (True, False):
            trucks = [k for k in sets["M"] if (k in p["frigo_trucks"]) == is_cold]
            busiest = max(sum(route_duration(i["path"], k, params_) for k, i in r.items()
                              if (k in p["frigo_trucks"]) == is_cold) for r in rr["routes_data"].values())
            need = int(math.ceil(busiest / (slack * p["tau_max"])))
            for _ in range(max(0, need - len(trucks))):
                k = max(sets["M"]) + 1
                sets["M"].append(k)
                p["Q"][str(k)], p["v"][str(k)] = p["Q"][str(trucks[0])], p["v"][str(trucks[0])]
                if is_cold:
                    p["frigo_trucks"].append(k)
                added = True
        if not added:
            break
    return inst


def fleet_count(inst):
    p = inst["parameters"]
    n_cold = len(p["frigo_trucks"])
    return n_cold, len(inst["sets"]["M"]) - n_cold


# ── Construction d'une instance ───────────────────────────────────────────────

def main_client(l):
    """Client l de la série principale, indépendant de la taille (emboîtement)."""
    angle = math.radians(137.508 * l)                # spirale de l'angle d'or
    r = radius(l)
    return {
        "xy": [round(50 + r * math.cos(angle), 2), round(50 + r * math.sin(angle), 2)],
        "cold": l % 2 == 1,                           # une seule classe par client
        "base": 4 + (l * 3) % 5,                      # demande de base 4..8 unités
        "window": "journee" if l <= N_EXACT else ("matin", "apres_midi", "journee")[l % 3],
        "price": 8.0 + (l % 4),                       # 8..11 €/unité
    }


def replicate_client(rng, n):
    """Client d'un réplicat : mêmes plages que la série principale, tirées au hasard."""
    angle, r = rng.uniform(0, 2 * math.pi), radius(n) * math.sqrt(rng.random())
    return {
        "xy": [round(50 + r * math.cos(angle), 2), round(50 + r * math.sin(angle), 2)],
        "cold": rng.random() < 0.5,
        "base": rng.randint(4, 8),
        "window": rng.choice(list(WINDOWS)),
        "price": float(rng.randint(8, 11)),
    }


def build(clients_spec, n_T, fleet_floor):
    """Instance à partir de la description des clients ; flotte = au moins
    fleet_floor (froid, ambiant), plus si la capacité ou le temps l'exigent."""
    clients = sorted(clients_spec)
    T = list(range(1, n_T + 1))
    cl = clients_spec
    q_lt = {f"{l},{t}": cl[l]["base"] + (l + t) % 3 for l in clients for t in T}   # 4..10
    cold = {f"{l},{t}": cl[l]["cold"] for l in clients for t in T}

    fleet, cap = {}, {}
    for is_cold, floor in ((True, fleet_floor[0]), (False, fleet_floor[1])):
        peak = max(sum(q_lt[f"{l},{t}"] for l in clients if cl[l]["cold"] == is_cold) for t in T)
        fleet[is_cold] = max(floor, math.ceil(1.5 * peak / Q_MAX))
        cap[is_cold] = min(Q_MAX, int(10 * math.ceil(1.5 * peak / fleet[is_cold] / 10)))
    M = list(range(1, fleet[True] + fleet[False] + 1))
    frigo = M[:fleet[True]]
    tau = CONSTANTS["tau_max"]
    params = {
        "q_lt": q_lt,
        "cold": cold,
        "v": {str(k): SPEED for k in M},
        "Q": {str(k): cap[k in frigo] for k in M},
        "frigo_trucks": frigo,
        **CONSTANTS,
        **depot_params(q_lt, cold, n_T),
        "P_sale": {str(l): cl[l]["price"] for l in clients},
        "ET": {str(l): round(WINDOWS[cl[l]["window"]][0] * tau, 2) for l in clients},
        "LT": {str(l): round(WINDOWS[cl[l]["window"]][1] * tau, 2) for l in clients},
        **client_capacity(q_lt, cold, clients, T),
    }
    coords = {"0": [50, 50], **{str(l): cl[l]["xy"] for l in clients}}
    return resize_fleet({
        "sets": {"N": [0] + clients, "clients": clients, "O": 0, "T": T, "M": M,
                 "coordinates": coords},
        "parameters": params,
    })


def main_series(sizes):
    """{n: instance} de la série principale ; la flotte d'une taille sert de
    plancher à la suivante, pour qu'elle ne diminue jamais (1 camion
    frigorifique + 1 standard au départ, plus dès que la capacité ou le temps
    l'exigent)."""
    out, floor = {}, (1, 1)
    for n in sorted(sizes):
        inst = build({l: main_client(l) for l in range(1, n + 1)}, periods(n), floor)
        floor = fleet_count(inst)
        out[n] = inst
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

def _write(path, inst):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(inst, fh)


def _summary(name, inst):
    p, s = inst["parameters"], inst["sets"]
    n_cold, n_amb = fleet_count(inst)
    print(f"écrit  {name:<32} T={len(s['T'])} camions={n_cold}+{n_amb} "
          f"Q={sorted(set(p['Q'].values()))} demande={sum(p['q_lt'].values())}")


def main(argv):
    series = main_series(SIZES)
    if "--replicates" in argv:
        i = argv.index("--replicates")
        n_rep = int(argv[i + 1])
        sizes = [int(a) for a in argv[i + 2:] if a.isdigit()]
        os.makedirs(REPLICATES_DIR, exist_ok=True)
        for n in sizes:
            for r in range(1, n_rep + 1):
                rng = random.Random(n * 7919 + r * 104729)
                inst = build({l: replicate_client(rng, n) for l in range(1, n + 1)},
                             periods(n), fleet_count(series[n]))
                name = f"instance_{n}_clients_r{r}.json"
                _write(os.path.join(REPLICATES_DIR, name), inst)
                _summary(os.path.join("replicates", name), inst)
        return
    for n, inst in series.items():
        name = f"instance_{n}_clients.json"
        _write(os.path.join(DATA_DIR, name), inst)
        _summary(name, inst)


if __name__ == "__main__":
    main(sys.argv[1:])
