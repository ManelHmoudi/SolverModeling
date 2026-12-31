"""Builds the results pages for the supervisor in Livrables_Prof/ (self-contained HTML).

    python -B scripts/build_livrables.py

Reads only existing result files (nothing is recomputed except statistics):
  * benchmarks/{dtlz,maf}/<algo>/igd_<problem>_M<m>.csv   IGD per run (30 seeds)
  * results/campaign/summary.csv and results/campaign/<n>/<algo>_seed<s>.json
  * benchmarks/cplex/validation.csv, data/instance_<n>_clients.json
Writes Livrables_Prof/{index,BENCHMARKS_DTLZ_MaF_RESULTATS,IRP_RESULTATS}.html
(inline CSS and SVG, no external resource).
"""
import csv
import glob
import html
import json
import os
import sys
import time

import numpy as np
from scipy.stats import mannwhitneyu

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from scripts.generate_synthetic_instances import SIZES      # noqa: E402
from solvers.nsga3.metrics import normalised_hv             # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "Livrables_Prof")
CAMPAIGN = os.path.join(BASE_DIR, "results", "campaign")
ALGOS = ("nsga3", "qinsga3", "moead")
LABEL = {"nsga3": "NSGA-III", "qinsga3": "QI-NSGA-III", "moead": "MOEA/D"}
COLOR = {"nsga3": "#257de0", "qinsga3": "#f47230", "moead": "#00b894"}   # dataviz slots 1-3
ALPHA = 0.05
MAIN_SIZES = sorted(SIZES)

CSS = """
:root{--bg:#f4f4f2;--surface:#fff;--border:#e1e1de;--text:#1a1a18;--text-2:#5f5f5b;--accent:#534ab7;
--c-nsga3:#257de0;--c-qinsga3:#f47230;--c-moead:#00b894;--hi:#fff1c2;--ok:#1f6f2c;--warn-bg:#fff7e0;--warn-bd:#e8cf8a}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif;background:var(--bg);
color:var(--text);padding:1.5rem 2rem 3rem;font-size:16px;line-height:1.55;max-width:1250px;margin:0 auto}
h1{font-size:26px;font-weight:700;letter-spacing:-.015em}
.meta{color:var(--text-2);font-size:15px;margin:6px 0 1.2rem;max-width:80ch}
.back{display:inline-block;color:var(--accent);font-size:14.5px;font-weight:600;text-decoration:none;margin-bottom:.6rem}
.back:hover{text-decoration:underline}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.1rem 1.3rem;margin-bottom:1.1rem}
.ct{font-size:13.5px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--text-2);margin-bottom:.7rem}
.card p,.card li{font-size:15px;margin-bottom:.4rem}
.card ul{padding-left:1.2rem}
.note{background:var(--warn-bg);border:1px solid var(--warn-bd);border-radius:10px;padding:.8rem 1rem;font-size:14.5px;margin-top:.6rem}
.pending{background:#eef1fb;border:1px solid #c9d1f0;border-radius:10px;padding:.7rem 1rem;font-size:14.5px;margin-bottom:1.1rem}
.score{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:1.1rem}
.sc{flex:1 1 250px;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:.8rem 1.1rem}
.sc .sl{font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:var(--text-2)}
.sc .sv{font-size:28px;font-weight:700;margin:2px 0}
.sc .su{font-size:13.5px;color:var(--text-2)}
.twrap{overflow-x:auto}
table{border-collapse:collapse;font-size:14px;width:100%}
th{text-align:right;padding:6px 9px;border-bottom:2px solid var(--border);font-size:12.5px;font-weight:700;
letter-spacing:.03em;color:var(--text-2);vertical-align:bottom}
td{padding:5px 9px;border-bottom:1px solid var(--border);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th:first-child,td:first-child,td.l,th.l{text-align:left}
tbody tr:nth-child(even) td{background:#fafaf8}
td.best{background:var(--hi)!important;font-weight:700}
tr.grp td{background:#efefec!important;font-weight:700;font-size:13px;color:var(--text-2)}
th.sep,td.sep{border-left:2px solid var(--border)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:baseline}
.verdict-q{color:var(--ok);font-weight:700}
.verdict-eq{color:var(--text-2)}
.pend{color:var(--text-2);font-style:italic}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:14px;margin-bottom:.6rem}
.rank{display:flex;flex-wrap:wrap;gap:24px}
.rank>div{flex:1 1 300px}
.rt{font-weight:700;font-size:15px}
.rs{font-size:13px;color:var(--text-2);margin-bottom:6px}
svg{max-width:100%;height:auto;display:block}
svg text{font-family:inherit}
.small{font-size:13.5px;color:var(--text-2);margin-top:.6rem}
code{font-family:ui-monospace,Consolas,monospace;font-size:13px}
.links{display:flex;flex-wrap:wrap;gap:14px;margin-top:1rem}
.links a{flex:1 1 320px;display:block;background:var(--surface);border:1px solid var(--border);border-radius:12px;
padding:1.1rem 1.3rem;text-decoration:none;color:var(--text)}
.links a:hover{border-color:var(--accent)}
.links b{display:block;font-size:18px;color:var(--accent);margin-bottom:4px}
"""


# ── Formatting helpers ────────────────────────────────────────────────────────

def esc(s):
    return html.escape(str(s), quote=True)


def fr(x, nd=3):
    """Number with a French decimal comma."""
    return f"{x:.{nd}f}".replace(".", ",")


def fr_sci(x):
    """IGD: scientific notation with a comma, e.g. 2,09e-02 -> 2,09·10⁻²."""
    m, e = f"{x:.2e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m.replace('.', ',')}·10{str(int(e)).translate(sup)}"


def fr_p(p):
    if p is None:
        return "—"
    if p < 0.001:
        return fr_sci(p)
    return fr(p, 3)


def fr_time(s):
    s = float(s)
    if s < 10:
        return f"{s:.1f} s".replace(".", ",")
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h".replace(".", ",")


def page(title, body, back=True):
    nav = '<a class="back" href="index.html">&larr; Retour &agrave; l&rsquo;accueil</a>' if back else ""
    return (f'<!DOCTYPE html>\n<html lang="fr"><head><meta charset="UTF-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{esc(title)}</title><style>{CSS}</style></head><body>{nav}{body}</body></html>\n")


def dot(algo):
    return f'<span class="dot" style="background:{COLOR[algo]}"></span>'


def legend(algos):
    return '<div class="legend">' + "".join(f"<span>{dot(a)}{LABEL[a]}</span>" for a in algos) + "</div>"


def column_path(x, y, w, h, r=4):
    """Column with rounded top, square baseline (SVG path)."""
    r = min(r, h, w / 2)
    return (f"M{x:.1f},{y + h:.1f}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}"
            f"H{x + w - r:.1f}Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f}V{y + h:.1f}Z")


# ── Benchmarks ────────────────────────────────────────────────────────────────

def read_igd(path):
    with open(path, encoding="utf-8") as fh:
        return np.array([float(r["igd"]) for r in csv.DictReader(fh)])


def load_benchmarks():
    """[(suite, problem, m, {algo: igd array})] in display order."""
    cases = []
    for suite in ("dtlz", "maf"):
        names = sorted({os.path.basename(f)[4:-4] for f in
                        glob.glob(os.path.join(BASE_DIR, "benchmarks", suite, "nsga3", "igd_*.csv"))})
        keyed = sorted((n.rsplit("_M", 1)[0], int(n.rsplit("_M", 1)[1])) for n in names)
        for prob, m in keyed:
            data = {a: read_igd(os.path.join(BASE_DIR, "benchmarks", suite, a, f"igd_{prob}_M{m}.csv"))
                    for a in ALGOS}
            cases.append((suite, prob, m, data))
    return cases


def duel(a, b):
    """'a', 'b' or '=' : two-sided Mann-Whitney at 5 %, winner by lower median."""
    if mannwhitneyu(a, b, alternative="two-sided").pvalue >= ALPHA:
        return "="
    ma, mb = np.median(a), np.median(b)
    return "a" if ma < mb else "b" if mb < ma else "="


def mean_ranks(cases, m):
    sums = {a: 0.0 for a in ALGOS}
    count = 0
    for _, _, mm, data in cases:
        if mm != m:
            continue
        means = np.array([data[a].mean() for a in ALGOS])
        order = np.argsort(means, kind="stable")
        ranks = np.empty(len(ALGOS))
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and means[order[j + 1]] == means[order[i]]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        for k, a in enumerate(ALGOS):
            sums[a] += ranks[k]
        count += 1
    return {a: sums[a] / count for a in ALGOS}, count


def rank_chart(ranks, n_prob, m):
    W, H, left, bottom, top = 340, 190, 34, 34, 22
    ph = H - bottom - top
    ymax = 3.0
    y_of = lambda v: top + ph * (1 - v / ymax)           # noqa: E731
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Rang moyen IGD, M = {m}">']
    for g in (0, 1, 2, 3):
        y = y_of(g)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W - 6}" y2="{y:.1f}" stroke="#e1e1de" stroke-width="1"/>'
                     f'<text x="{left - 6}" y="{y + 4:.1f}" font-size="11" fill="#5f5f5b" text-anchor="end">{g}</text>')
    slot = (W - 6 - left) / len(ALGOS)
    bw = 24
    for i, a in enumerate(ALGOS):
        cx = left + slot * (i + 0.5)
        r = ranks[a]
        y = y_of(r)
        parts.append(f'<path d="{column_path(cx - bw / 2, y, bw, y_of(0) - y)}" fill="{COLOR[a]}">'
                     f"<title>{LABEL[a]} : rang moyen {fr(r, 2)} sur {n_prob} cas (M = {m})</title></path>"
                     f'<text x="{cx:.1f}" y="{y - 6:.1f}" font-size="13" font-weight="700" fill="#1a1a18" '
                     f'text-anchor="middle">{fr(r, 2)}</text>'
                     f'<text x="{cx:.1f}" y="{H - 12}" font-size="12" fill="#1a1a18" text-anchor="middle">{LABEL[a]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def build_benchmarks(cases):
    pairs = [("qinsga3", "nsga3"), ("qinsga3", "moead"), ("nsga3", "moead")]
    rows, totals = [], {p: [0, 0, 0] for p in pairs}
    for suite, prob, m, data in cases:
        med = {a: float(np.median(data[a])) for a in ALGOS}
        mean = {a: float(data[a].mean()) for a in ALGOS}
        bm, bme = min(med.values()), min(mean.values())
        cells = [f'<td class="l"><b>{prob}</b></td><td>{m}</td>']
        for k, a in enumerate(ALGOS):
            sep = ' sep' if k == 0 else ""
            cells.append(f'<td class="{"best" if med[a] == bm else ""}{sep}">{fr_sci(med[a])}</td>')
            cells.append(f'<td class="{"best" if mean[a] == bme else ""}">{fr_sci(mean[a])}</td>')
        for k, (a, b) in enumerate(pairs):
            res = duel(data[a], data[b])
            idx = {"a": 0, "b": 1, "=": 2}[res]
            totals[(a, b)][idx] += 1
            txt = (f"{dot(a)}{LABEL[a]}" if res == "a" else f"{dot(b)}{LABEL[b]}" if res == "b"
                   else '<span class="verdict-eq">&Eacute;galit&eacute;</span>')
            cells.append(f'<td class="l{" sep" if k == 0 else ""}">{txt}</td>')
        rows.append((suite, "<tr>" + "".join(cells) + "</tr>"))
    body_rows, last = [], None
    for suite, tr in rows:
        if suite != last:
            body_rows.append(f'<tr class="grp"><td colspan="11">{"DTLZ1&ndash;7" if suite == "dtlz" else "MaF1&ndash;7"}</td></tr>')
            last = suite
        body_rows.append(tr)

    score = "".join(
        f'<div class="sc"><div class="sl">{dot(a)}{LABEL[a]} vs {dot(b)}{LABEL[b]}</div>'
        f'<div class="sv">{t[0]} / {t[1]} / {t[2]}</div>'
        f'<div class="su">victoires / d&eacute;faites / &eacute;galit&eacute;s de {LABEL[a]} ({sum(t)} cas)</div></div>'
        for (a, b), t in totals.items())

    rank_blocks = []
    ranks_out = {}
    for m in (3, 4):
        rk, n_prob = mean_ranks(cases, m)
        ranks_out[m] = rk
        rank_blocks.append(f'<div><div class="rt">M = {m}</div>'
                           f'<div class="rs">rang moyen de l&rsquo;IGD moyenne sur {n_prob} probl&egrave;mes &mdash; plus bas = meilleur</div>'
                           f"{rank_chart(rk, n_prob, m)}</div>")

    n_cases = len(cases)
    body = f"""
<h1>Benchmarks DTLZ / MaF &mdash; NSGA-III, QI-NSGA-III, MOEA/D</h1>
<p class="meta">Probl&egrave;mes de test &agrave; 3 et 4 objectifs, m&ecirc;me protocole pour les trois algorithmes.
G&eacute;n&eacute;r&eacute; le {time.strftime('%d/%m/%Y')} &agrave; partir des fichiers <code>benchmarks/&lt;suite&gt;/&lt;algo&gt;/igd_*.csv</code>.</p>

<div class="card"><div class="ct">Protocole</div><ul>
<li>{n_cases} cas : DTLZ1&ndash;4 et MaF1&ndash;7 &agrave; M = 3 et M = 4, DTLZ5&ndash;7 &agrave; M = 3 uniquement.</li>
<li>Budget d&rsquo;environ 30&nbsp;000 &eacute;valuations par ex&eacute;cution, 30 graines identiques pour les trois algorithmes.</li>
<li>Indicateur : IGD vers le vrai front de Pareto (plus bas = meilleur), sur le dernier ensemble non domin&eacute;.</li>
<li>Comparaison deux &agrave; deux : test de Mann-Whitney bilat&eacute;ral au seuil de 5&nbsp;% ; si la diff&eacute;rence est significative,
le gagnant est celui de plus faible m&eacute;diane, sinon &eacute;galit&eacute;.</li>
</ul></div>

<div class="ct">Bilan victoires / d&eacute;faites / &eacute;galit&eacute;s</div>
<div class="score">{score}</div>

<div class="card"><div class="ct">Classement moyen (rang IGD)</div>
{legend(ALGOS)}
<div class="rank">{"".join(rank_blocks)}</div>
<p class="small">Pour chaque probl&egrave;me, les algorithmes sont class&eacute;s par IGD moyenne (rang 1 = meilleur, ex aequo = rang moyen),
puis le rang est moyenn&eacute; sur les probl&egrave;mes ; m&ecirc;me m&eacute;thode que la page Benchmarking de l&rsquo;application.</p></div>

<div class="card"><div class="ct">R&eacute;sultats par cas (IGD, 30 ex&eacute;cutions)</div>
<div class="twrap"><table>
<thead><tr><th class="l" rowspan="2">Probl&egrave;me</th><th rowspan="2">M</th>
<th colspan="2" class="sep">{dot('nsga3')}NSGA-III</th><th colspan="2" class="sep">{dot('qinsga3')}QI-NSGA-III</th>
<th colspan="2" class="sep">{dot('moead')}MOEA/D</th>
<th class="l sep">QI vs NSGA-III</th><th class="l">QI vs MOEA/D</th><th class="l">NSGA-III vs MOEA/D</th></tr>
<tr><th class="sep">m&eacute;diane</th><th>moyenne</th><th class="sep">m&eacute;diane</th><th>moyenne</th>
<th class="sep">m&eacute;diane</th><th>moyenne</th><th class="sep"></th><th></th><th></th></tr></thead>
<tbody>{"".join(body_rows)}</tbody></table></div>
<p class="small">Cellule surlign&eacute;e en gras = meilleure valeur (m&eacute;diane ou moyenne) parmi les trois algorithmes.
Les trois derni&egrave;res colonnes donnent le gagnant du test de Mann-Whitney (5&nbsp;%).</p></div>
"""
    return page("Benchmarks DTLZ / MaF", body), totals, ranks_out


# ── IRP campaign ──────────────────────────────────────────────────────────────

def read_summary():
    out = {}
    with open(os.path.join(CAMPAIGN, "summary.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[int(r["clients"]), r["algo"]] = r
    return out


def seed_wins(n):
    """(paired seeds, seeds where QI-NSGA-III has a strictly higher HV) recomputed from the run files."""
    fronts = {}
    for path in glob.glob(os.path.join(CAMPAIGN, str(n), "*_seed*.json")):
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        fronts[r["algo"], r["seed"]] = np.array(r["F"])
    if not fronts:
        return 0, 0
    hv = normalised_hv(fronts)
    seeds = [s for (a, s) in fronts if a == "nsga3" and ("qinsga3", s) in fronts]
    return len(seeds), sum(hv["qinsga3", s] > hv["nsga3", s] for s in seeds)


def read_cplex():
    rows = []
    with open(os.path.join(BASE_DIR, "benchmarks", "cplex", "validation.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def instance_info(n):
    with open(os.path.join(BASE_DIR, "data", f"instance_{n}_clients.json"), encoding="utf-8") as fh:
        inst = json.load(fh)
    s, p = inst["sets"], inst["parameters"]
    q = sorted(set(p["Q"].values()))
    return {"periods": len(s["T"]), "trucks": len(s["M"]), "frigo": len(p["frigo_trucks"]),
            "q": f"{q[0]}" if len(q) == 1 else f"{q[0]}&ndash;{q[-1]}"}


def line_chart(sizes, series):
    """HV versus number of clients, categorical x axis (one slot per size)."""
    W, H, L, R, T, B = 1000, 360, 52, 120, 16, 46
    pw, ph = W - L - R, H - T - B
    n = len(sizes)
    x_of = lambda i: L + pw * (i + 0.5) / n               # noqa: E731
    y_of = lambda v: T + ph * (1 - v / 0.9)               # noqa: E731
    p = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Hypervolume moyen en fonction du nombre de clients">']
    for g in (0, 0.2, 0.4, 0.6, 0.8):
        y = y_of(g)
        p.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#e1e1de" stroke-width="1"/>'
                 f'<text x="{L - 8}" y="{y + 4:.1f}" font-size="12" fill="#5f5f5b" text-anchor="end">{fr(g, 1)}</text>')
    for i, s in enumerate(sizes):
        p.append(f'<text x="{x_of(i):.1f}" y="{H - B + 18}" font-size="11" fill="#5f5f5b" text-anchor="middle">{s}</text>')
    p.append(f'<text x="{L + pw / 2:.0f}" y="{H - 8}" font-size="12.5" fill="#5f5f5b" text-anchor="middle">'
             f"Nombre de clients (une position par instance, axe non proportionnel)</text>"
             f'<text transform="translate(14 {T + ph / 2:.0f}) rotate(-90)" font-size="12.5" fill="#5f5f5b" '
             f'text-anchor="middle">Hypervolume normalis&eacute; moyen</text>')
    ends = {}
    for algo, pts in series.items():
        d = " ".join(f"{'M' if k == 0 else 'L'}{x_of(i):.1f},{y_of(v):.1f}" for k, (i, v, _, _) in enumerate(pts))
        p.append(f'<path d="{d}" fill="none" stroke="{COLOR[algo]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        ends[algo] = pts[-1]
    for algo, pts in series.items():
        for i, v, sd, runs in pts:
            p.append(f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="4" fill="{COLOR[algo]}" stroke="#fff" stroke-width="2">'
                     f"<title>{LABEL[algo]}, {sizes[i]} clients : HV {fr(v, 4)} (&plusmn; {fr(sd, 4)}, {runs} ex&eacute;cutions)</title></circle>")
    # direct labels at the right end, nudged apart when the two ends are close
    ys = {a: y_of(e[1]) for a, e in ends.items()}
    a_hi, a_lo = sorted(ys, key=ys.get)
    if ys[a_lo] - ys[a_hi] < 16:
        mid = (ys[a_lo] + ys[a_hi]) / 2
        ys[a_hi], ys[a_lo] = mid - 8, mid + 8
    for a, y in ys.items():
        p.append(f'<text x="{W - R + 12}" y="{y + 4:.1f}" font-size="13" font-weight="700" fill="#1a1a18">{LABEL[a]}</text>')
    p.append("</svg>")
    return "".join(p)


def verdict(p, hv_n, hv_q):
    if p is None:
        return '<span class="verdict-eq">&mdash;</span>'
    if p < ALPHA:
        return ('<span class="verdict-q">QI meilleur</span>' if hv_q > hv_n
                else '<b>NSGA-III meilleur</b>')
    return '<span class="verdict-eq">&Eacute;galit&eacute;</span>'


def build_irp():
    summ = read_summary()
    done = [n for n in MAIN_SIZES if (n, "nsga3") in summ]
    pending = [n for n in MAIN_SIZES if n not in done]
    rows, series = [], {"nsga3": [], "qinsga3": []}
    verdicts = {}
    for i, n in enumerate(done):
        sn, sq = summ[n, "nsga3"], summ[n, "qinsga3"]
        hn, hq = float(sn["hv_mean"]), float(sq["hv_mean"])
        p = float(sn["wilcoxon_p"]) if sn["wilcoxon_p"] else None
        paired, wins = seed_wins(n)
        v = verdict(p, hn, hq)
        verdicts[n] = "QI" if (p is not None and p < ALPHA and hq > hn) else "NSGA" if (
            p is not None and p < ALPHA) else "EQ"
        best_hv = max(hn, hq)
        for algo, r in (("nsga3", sn), ("qinsga3", sq)):
            series[algo].append((i, float(r["hv_mean"]), float(r["hv_std"]), int(r["runs"])))
        rows.append(
            f'<tr><td><b>{n}</b></td><td>{sn["runs"]}</td>'
            f'<td class="sep{" best" if hn == best_hv else ""}">{fr(hn, 4)} &plusmn; {fr(float(sn["hv_std"]), 4)}</td>'
            f'<td class="{"best" if hq == best_hv else ""}">{fr(hq, 4)} &plusmn; {fr(float(sq["hv_std"]), 4)}</td>'
            f'<td class="sep">{fr_p(p)}</td><td>{wins} / {paired}</td>'
            f'<td class="sep">{fr_time(sn["time_mean_s"])}</td><td>{fr_time(sq["time_mean_s"])}</td>'
            f'<td class="l sep">{v}</td></tr>')
    for n in pending:
        rows.append(f'<tr><td><b>{n}</b></td><td colspan="8" class="l pend">800 clients : en attente &mdash; &agrave; ex&eacute;cuter</td></tr>')

    qi_sizes = [n for n in done if verdicts[n] == "QI"]
    eq_sizes = [n for n in done if verdicts[n] == "EQ"]
    nsga_sizes = [n for n in done if verdicts[n] == "NSGA"]

    def ranges(lst):
        return ", ".join(map(str, lst)) if lst else "aucune"

    verdict_html = (
        f'<div class="score"><div class="sc"><div class="sl">QI-NSGA-III meilleur (p &lt; 0,05)</div>'
        f'<div class="sv">{len(qi_sizes)} / {len(done)}</div><div class="su">tailles : {ranges(qi_sizes)}</div></div>'
        f'<div class="sc"><div class="sl">&Eacute;galit&eacute; statistique</div><div class="sv">{len(eq_sizes)} / {len(done)}</div>'
        f'<div class="su">tailles : {ranges(eq_sizes)}</div></div>'
        f'<div class="sc"><div class="sl">NSGA-III meilleur</div><div class="sv">{len(nsga_sizes)} / {len(done)}</div>'
        f'<div class="su">tailles : {ranges(nsga_sizes)}</div></div></div>')

    # CPLEX validation
    cplex = read_cplex()
    cpx_rows = []
    for r in cplex:
        n, obj = int(r["clients"]), r["objective"]
        optimal = r["status"].startswith("integer optimal")
        value = float(r["value"])
        cells = [f'<td><b>{n}</b></td><td>{obj}</td><td>{int(r["n_vars"])}</td>',
                 f'<td class="sep">{fr(value, 4)}</td>',
                 f'<td class="l">{"optimal prouv&eacute;" if optimal else "non prouv&eacute; (" + esc(r["status"]) + ", &eacute;cart de borne " + fr(float(r["gap_pct"]), 2) + " %)"}</td>',
                 f'<td>{fr_time(r["time_s"])}</td>']
        for algo in ("nsga3", "qinsga3"):
            s = summ.get((n, algo))
            if s and s.get(f"best_{obj}") and s.get(f"gap_{obj}_pct"):
                cells.append(f'<td class="{"sep" if algo == "nsga3" else ""}">{fr(float(s[f"best_{obj}"]), 4)} '
                             f'<span class="small">({fr(float(s[f"gap_{obj}_pct"]), 2)} %)</span></td>')
            else:
                cells.append(f'<td class="{"sep" if algo == "nsga3" else ""}">&mdash;</td>')
        cpx_rows.append("<tr>" + "".join(cells) + "</tr>")

    # instances
    inst_rows = []
    for n in MAIN_SIZES:
        info = instance_info(n)
        if n in done:
            runs = f'{summ[n, "nsga3"]["runs"]} + {summ[n, "qinsga3"]["runs"]}'
            status = "termin&eacute;"
        else:
            runs, status = "&mdash;", '<span class="pend">&agrave; ex&eacute;cuter</span>'
        inst_rows.append(f'<tr><td><b>{n}</b></td><td>{info["periods"]}</td><td>{info["trucks"]}</td>'
                         f'<td>{info["frigo"]}</td><td>{info["trucks"] - info["frigo"]}</td><td>{info["q"]}</td>'
                         f'<td>{runs}</td><td class="l">{status}</td></tr>')

    first_seeds = summ[done[0], "nsga3"]["runs"]
    n_big = [n for n in done if summ[n, "nsga3"]["runs"] != first_seeds]
    body = f"""
<h1>IRP multi-objectifs &mdash; NSGA-III vs QI-NSGA-III</h1>
<p class="meta">Campagne sur la s&eacute;rie d&rsquo;instances de 3 &agrave; 800 clients. G&eacute;n&eacute;r&eacute; le {time.strftime('%d/%m/%Y')}
&agrave; partir de <code>results/campaign/summary.csv</code>, des ex&eacute;cutions <code>results/campaign/&lt;n&gt;/*.json</code>
et de <code>benchmarks/cplex/validation.csv</code>.</p>

<div class="pending"><b>800 clients : en attente.</b> L&rsquo;instance existe mais la campagne n&rsquo;a pas encore &eacute;t&eacute; ex&eacute;cut&eacute;e.
&nbsp;<b>Ablation : en cours de pr&eacute;paration</b> (variantes de QI-NSGA-III pour isoler l&rsquo;effet de chaque composant).</div>

<div class="card"><div class="ct">M&eacute;thode</div><ul>
<li>M&ecirc;me budget pour les deux algorithmes : population 200 &times; 300 g&eacute;n&eacute;rations = 60&nbsp;000 &eacute;valuations.</li>
<li>M&ecirc;mes graines pour les deux algorithmes : 30 graines par instance ({"20 &agrave; partir de " + str(n_big[0]) + " clients" if n_big else "toutes identiques"}, ex&eacute;cutions de plusieurs heures).</li>
<li>Indicateur : hypervolume (HV) normalis&eacute; sur l&rsquo;union des fronts de l&rsquo;instance, point de r&eacute;f&eacute;rence 1,1 sur chaque objectif ; plus haut = meilleur.</li>
<li>Test : Wilcoxon appari&eacute; sur les HV des graines communes, seuil p &lt; 0,05. &laquo;&nbsp;QI meilleur&nbsp;&raquo; = p &lt; 0,05 et HV moyen de QI-NSGA-III sup&eacute;rieur ; sinon &laquo;&nbsp;&Eacute;galit&eacute;&nbsp;&raquo;.</li>
<li>Pour chaque graine, les fronts ont les m&ecirc;mes r&egrave;gles : ensemble non domin&eacute; r&eacute;alisable de la derni&egrave;re population, r&eacute;paration finale identique.</li>
</ul>
<div class="note">Les probabilit&eacute;s des Q-bits restent proches de 0,5 au cours des ex&eacute;cutions ; le gain observ&eacute; provient principalement du croisement par blocs (ablation &agrave; venir).</div>
</div>

<div class="ct">Verdict global</div>
{verdict_html}

<div class="card"><div class="ct">Hypervolume en fonction du nombre de clients</div>
{legend(("nsga3", "qinsga3"))}
{line_chart(done, series)}
<p class="small">Moyenne sur les ex&eacute;cutions (30 jusqu&rsquo;&agrave; 300 clients, 20 ensuite). Survoler un point donne la valeur et l&rsquo;&eacute;cart-type ; le tableau ci-dessous reprend toutes les valeurs.</p></div>

<div class="card"><div class="ct">R&eacute;sultats par taille d&rsquo;instance</div>
<div class="twrap"><table>
<thead><tr><th>Clients</th><th>Ex&eacute;c. / algo</th>
<th class="sep">{dot('nsga3')}HV NSGA-III (moy. &plusmn; &eacute;c.-type)</th><th>{dot('qinsga3')}HV QI-NSGA-III (moy. &plusmn; &eacute;c.-type)</th>
<th class="sep">p (Wilcoxon)</th><th>Graines gagn&eacute;es par QI</th>
<th class="sep">Temps / ex. NSGA-III</th><th>Temps / ex. QI-NSGA-III</th><th class="l sep">Verdict</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p class="small">Meilleur HV moyen surlign&eacute;. &laquo;&nbsp;Graines gagn&eacute;es par QI&nbsp;&raquo; : nombre de graines o&ugrave; QI-NSGA-III a un HV strictement sup&eacute;rieur
(recalcul&eacute; depuis les fichiers d&rsquo;ex&eacute;cution).</p></div>

<div class="card"><div class="ct">Validation par CPLEX (optimisation mono-objectif de chaque objectif)</div>
<div class="twrap"><table>
<thead><tr><th>Clients</th><th>Obj.</th><th>Variables</th><th class="sep">Valeur CPLEX</th><th class="l">Statut</th><th>Temps</th>
<th class="sep">{dot('nsga3')}Meilleur NSGA-III (&eacute;cart)</th><th class="sep">{dot('qinsga3')}Meilleur QI-NSGA-III (&eacute;cart)</th></tr></thead>
<tbody>{"".join(cpx_rows)}</tbody></table></div>
<p class="small">&Eacute;cart = (meilleure valeur trouv&eacute;e sur toutes les graines &minus; valeur CPLEX) / valeur CPLEX ; 0 % = optimum atteint.
Au-del&agrave; de 25 clients (et pour f1 &agrave; 25 clients) CPLEX ne donne pas de valeur : pas de r&eacute;f&eacute;rence exacte.</p></div>

<div class="card"><div class="ct">Instances de la campagne</div>
<div class="twrap"><table>
<thead><tr><th>Clients</th><th>P&eacute;riodes</th><th>Camions</th><th>dont frigorifiques</th><th>non frigorifiques</th>
<th>Capacit&eacute; Q</th><th>Ex&eacute;c. (NSGA-III + QI)</th><th class="l">Statut</th></tr></thead>
<tbody>{"".join(inst_rows)}</tbody></table></div></div>
"""
    return page("IRP — NSGA-III vs QI-NSGA-III", body), verdicts, pending


def build_index():
    body = f"""
<h1>R&eacute;sultats &mdash; optimisation multi-objectifs de l&rsquo;IRP</h1>
<p class="meta">NSGA-III, QI-NSGA-III (croisement quantique par blocs) et MOEA/D. Pages g&eacute;n&eacute;r&eacute;es le {time.strftime('%d/%m/%Y')}
&agrave; partir des r&eacute;sultats courants du projet.</p>
<div class="links">
<a href="BENCHMARKS_DTLZ_MaF_RESULTATS.html"><b>Benchmarks DTLZ / MaF</b>IGD sur 25 cas de test, comparaison deux &agrave; deux (Mann-Whitney) et rang moyen des trois algorithmes.</a>
<a href="IRP_RESULTATS.html"><b>Campagne IRP (3 &agrave; 700 clients)</b>Hypervolume NSGA-III vs QI-NSGA-III par taille d&rsquo;instance, validation CPLEX, description des instances.</a>
</div>
<div class="pending" style="margin-top:1.2rem"><b>800 clients : en attente.</b> &nbsp;<b>Ablation : en cours de pr&eacute;paration.</b></div>
"""
    return page("Résultats — accueil", body, back=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cases = load_benchmarks()
    bench_html, totals, ranks = build_benchmarks(cases)
    irp_html, verdicts, pending = build_irp()
    for name, content in (("BENCHMARKS_DTLZ_MaF_RESULTATS.html", bench_html), ("IRP_RESULTATS.html", irp_html),
                          ("index.html", build_index())):
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as fh:
            fh.write(content)
    print(f"{len(cases)} benchmark cases")
    for (a, b), t in totals.items():
        print(f"  {LABEL[a]} vs {LABEL[b]}: {t[0]}/{t[1]}/{t[2]}")
    for m, rk in ranks.items():
        print(f"  mean rank M={m}: " + ", ".join(f"{LABEL[a]} {rk[a]:.2f}" for a in ALGOS))
    print("IRP verdicts:", ", ".join(f"{n}:{v}" for n, v in verdicts.items()), "| pending:", pending)
    print("written", os.path.relpath(OUT_DIR, BASE_DIR))


if __name__ == "__main__":
    main()
