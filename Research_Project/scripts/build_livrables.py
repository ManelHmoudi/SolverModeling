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

LIGHT = ("color-scheme:light;--bg:#f4f4f1;--surface:#fff;--border:#dcdcd7;--text:#1a1a18;--text-2:#55554f;"
         "--accent:#4a41ad;--grid:#e3e3de;--zebra:#f7f7f4;--grp:#ebebe6;--hover:#eeeef9;"
         "--c-nsga3:#257de0;--c-qinsga3:#f47230;--c-moead:#00b894;"
         "--win:#4a41ad;--on-win:#fff;--eq:#d9d9d3;--on-eq:#1a1a18;--lose:#b8322f;--on-lose:#fff;"
         "--tint-win:#e9e7fa;--tint-lose:#fbe7e6;--tint-eq:#ecece8")
DARK = ("color-scheme:dark;--bg:#121214;--surface:#1c1c1f;--border:#323237;--text:#ececea;--text-2:#a8a8a3;"
        "--accent:#a99ff3;--grid:#303034;--zebra:#212125;--grp:#2a2a2f;--hover:#2a2a3a;"
        "--c-nsga3:#338ced;--c-qinsga3:#e76624;--c-moead:#00a888;"
        "--win:#9887ef;--on-win:#14131f;--eq:#47474c;--on-eq:#ececea;--lose:#eb6263;--on-lose:#1c0f0f;"
        "--tint-win:#2b2850;--tint-lose:#4a2424;--tint-eq:#2f2f33")

CSS_BASE = """
:root{@@LIGHT@@}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){@@DARK@@}}
:root[data-theme=dark]{@@DARK@@}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{-webkit-text-size-adjust:100%}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif;background:var(--bg);
color:var(--text);font-size:17px;line-height:1.6;max-width:1360px;margin:0 auto;padding:0 clamp(1rem,4vw,3rem) 4rem}
.topbar{position:sticky;top:0;z-index:30;display:flex;justify-content:space-between;align-items:center;gap:1rem;
background:var(--bg);padding:.8rem 0;margin-bottom:.8rem;min-height:3.4rem}
.back{color:var(--accent);font-size:16px;font-weight:600;text-decoration:none}
.back:hover{text-decoration:underline}
#theme{margin-left:auto;display:inline-flex;align-items:center;gap:.5rem;cursor:pointer;font:inherit;font-size:15px;
font-weight:600;color:var(--text);background:var(--surface);border:1px solid var(--border);border-radius:999px;padding:.4rem 1rem}
#theme:hover{border-color:var(--accent)}
#theme:focus-visible,a:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
h1{font-size:clamp(26px,3.4vw,36px);font-weight:700;letter-spacing:-.02em;line-height:1.2;margin-bottom:.5rem}
h2{font-size:22px;font-weight:700;letter-spacing:-.01em;margin-bottom:.35rem}
.lede{color:var(--text-2);font-size:18px;margin-bottom:2rem;max-width:75ch}
.card{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:1.6rem 1.8rem;margin-bottom:1.6rem}
.cap{color:var(--text-2);font-size:16px;margin-bottom:1.2rem;max-width:95ch}
.card ul{padding-left:1.3rem}
.card li{margin-bottom:.55rem;max-width:100ch}
.card li::marker{color:var(--accent)}
.note{background:var(--tint-eq);border-left:4px solid var(--accent);border-radius:8px;padding:.9rem 1.1rem;margin-top:1rem;font-size:16px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.key-line{display:flex;flex-wrap:wrap;gap:.6rem 1.6rem;font-size:15.5px;color:var(--text-2);margin-bottom:.9rem;align-items:center}
.key-line b{color:var(--text)}
.twrap{overflow-x:auto;border:1px solid var(--border);border-radius:10px}
.twrap.scroll{max-height:78vh;overflow:auto}
table{border-collapse:separate;border-spacing:0;font-size:15.5px;width:100%}
table.dense th,table.dense td{padding-left:.65rem;padding-right:.65rem}
td.st-col{white-space:normal;min-width:8.5rem}
table.compact{width:auto;min-width:min(100%,780px)}
th{text-align:right;padding:.7rem 1rem;border-bottom:2px solid var(--border);font-size:14px;font-weight:700;
color:var(--text-2);vertical-align:bottom;background:var(--surface);line-height:1.3}
thead th{position:sticky;top:0;z-index:2;height:50px}
thead tr.h2 th{top:50px;text-align:right;white-space:nowrap}
td{padding:.8rem 1rem;border-bottom:1px solid var(--border);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;
height:3.1rem}
th.l,td.l,th:first-child,td:first-child{text-align:left}
th.c,td.c{text-align:center}
tbody tr:nth-child(even) td{background:var(--zebra)}
tbody tr:hover td{background:var(--hover)}
tr.grp td{background:var(--grp)!important;font-weight:700;font-size:16.5px;color:var(--text);
border-top:2px solid var(--text-2);border-bottom:1px solid var(--text-2);height:2.9rem}
tr:last-child td{border-bottom:0}
th.sep,td.sep{border-left:2px solid var(--border)}
td.best{font-weight:700}
.st{display:inline-block;width:1.15em;text-align:center;color:var(--accent);font-size:.95em}
.dot{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px;vertical-align:baseline}
.d-nsga3{background:var(--c-nsga3)}.d-qinsga3{background:var(--c-qinsga3)}.d-moead{background:var(--c-moead)}
.badge{display:inline-block;padding:.12rem .7rem;border-radius:999px;font-size:14.5px;font-weight:600;border:1px solid transparent}
.b-win{background:var(--tint-win);color:var(--text);border-color:var(--win)}
.b-lose{background:var(--tint-lose);color:var(--text);border-color:var(--lose)}
.b-eq{background:var(--tint-eq);color:var(--text-2);border-color:var(--border)}
.muted{color:var(--text-2);font-weight:400}
.small{font-size:14.5px;color:var(--text-2);margin-top:.9rem}
.legend{display:flex;flex-wrap:wrap;gap:.4rem 1.6rem;font-size:15.5px;margin-bottom:1rem}
.outcome{margin-bottom:1.5rem;padding-bottom:1.5rem;border-bottom:1px solid var(--border)}
.outcome:last-child{margin-bottom:0;padding-bottom:0;border-bottom:0}
.outcome h3{font-size:18.5px;font-weight:700;margin-bottom:.8rem}
.bar{display:flex;gap:2px;height:44px;margin-bottom:1rem}
.seg{display:flex;align-items:center;justify-content:center;font-weight:700;font-size:17px;min-width:1.6rem}
.seg:first-child{border-radius:8px 0 0 8px}.seg:last-child{border-radius:0 8px 8px 0}.seg:only-child{border-radius:8px}
.seg.win,.key.win{background:var(--win);color:var(--on-win)}
.seg.eq,.key.eq{background:var(--eq);color:var(--on-eq)}
.seg.lose,.key.lose{background:var(--lose);color:var(--on-lose)}
.counts{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem 1.6rem}
.cnt{display:flex;gap:.7rem;align-items:flex-start}
.key{flex:none;width:14px;height:14px;border-radius:4px;margin-top:.4rem}
.cnt b{font-size:16.5px}
.cnt .cd{font-size:15px;color:var(--text-2)}
.rank{display:flex;flex-wrap:wrap;gap:2rem 3rem}
.rank>div{flex:1 1 340px;max-width:560px}
.rt{font-weight:700;font-size:18px}
.rs{font-size:15px;color:var(--text-2);margin-bottom:.5rem}
svg{max-width:100%;height:auto;display:block}
svg text{font-family:inherit}
.gl{stroke:var(--grid)}.t1{fill:var(--text)}.t2{fill:var(--text-2)}
.f-nsga3{fill:var(--c-nsga3)}.f-qinsga3{fill:var(--c-qinsga3)}.f-moead{fill:var(--c-moead)}
.s-nsga3{stroke:var(--c-nsga3)}.s-qinsga3{stroke:var(--c-qinsga3)}.s-moead{stroke:var(--c-moead)}
.ring{stroke:var(--surface)}
.links{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1.4rem;margin-top:.5rem}
.links a{display:block;background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:1.8rem 2rem;
text-decoration:none;color:var(--text-2);font-size:17px}
.links a:hover{border-color:var(--accent)}
.links b{display:block;font-size:22px;color:var(--accent);margin-bottom:.5rem}
@media (max-width:640px){body{font-size:16px}.card{padding:1.1rem 1rem}td,th{padding:.6rem .7rem}.seg{font-size:15px}}
"""
CSS = CSS_BASE.replace("@@LIGHT@@", LIGHT).replace("@@DARK@@", DARK)

CSS_DETAILS = r"""
details.card{padding:0;margin-bottom:1rem;overflow:hidden}
details.card[open]{padding-bottom:1.6rem}
details.card>:not(summary){margin-left:1.8rem;margin-right:1.8rem}
details.card>summary{display:flex;align-items:center;gap:.8rem;width:100%;cursor:pointer;list-style:none;padding:1.15rem 1.8rem;user-select:none}
details.card>summary::-webkit-details-marker{display:none}
details.card>summary::before{content:"\25B8";flex:none;color:var(--accent);font-size:1.4em;line-height:1;transition:transform .15s}
details.card[open]>summary::before{transform:rotate(90deg)}
details.card>summary:hover{background:var(--hover)}
details.card>summary:focus-visible{outline:3px solid var(--accent);outline-offset:-3px}
details.card>summary h2{margin:0}
details.card[open]>summary{margin-bottom:1rem}
@media print{details.card>*:not(summary){display:block}}
@media (max-width:640px){details.card{padding:0}details.card>summary{padding:1rem}details.card>:not(summary){margin-left:1rem;margin-right:1rem}}
"""

THEME_HEAD = ("<script>(function(){try{var q=new URLSearchParams(location.search).get('theme');"
              "var t=(q==='dark'||q==='light')?q:localStorage.getItem('theme');"
              "if(t==='dark'||t==='light')document.documentElement.setAttribute('data-theme',t);}catch(e){}})();</script>")
THEME_BODY = """<script>(function(){var b=document.getElementById('theme'),r=document.documentElement,
mq=matchMedia('(prefers-color-scheme: dark)');
function eff(){return r.getAttribute('data-theme')||(mq.matches?'dark':'light');}
function sync(){var d=eff()==='dark';b.setAttribute('aria-pressed',d);
b.innerHTML=d?'<span aria-hidden="true">\\u2600</span> Mode clair':'<span aria-hidden="true">\\u263E</span> Mode sombre';}
b.addEventListener('click',function(){var n=eff()==='dark'?'light':'dark';r.setAttribute('data-theme',n);
try{localStorage.setItem('theme',n);}catch(e){}sync();});
if(mq.addEventListener)mq.addEventListener('change',sync);sync();})();</script>"""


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
    nav = '<a class="back" href="index.html">&larr; Retour &agrave; l&rsquo;accueil</a>' if back else "<span></span>"
    return (f'<!DOCTYPE html>\n<html lang="fr"><head><meta charset="UTF-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{esc(title)}</title>{THEME_HEAD}<style>{CSS}{CSS_DETAILS if back else ''}</style></head><body>"
            f'<div class="topbar">{nav}<button id="theme" type="button">Mode sombre</button></div>'
            f"{body}{THEME_BODY}</body></html>\n")


def dot(algo):
    return f'<span class="dot d-{algo}"></span>'


def legend(algos):
    return '<div class="legend">' + "".join(f"<span>{dot(a)}{LABEL[a]}</span>" for a in algos) + "</div>"


def star(best):
    """Fixed-width marker so that numbers stay aligned whether or not they are the best."""
    if best:
        return '<span class="st" title="meilleure valeur">&#9733;<span class="sr"> (meilleure valeur)</span></span>'
    return '<span class="st"></span>'


def plural(n, one, many):
    return f"{n} {one if n <= 1 else many}"


def outcome(title, who, counts, one, many, subs, details=None):
    """Stacked 100 % bar + three labelled counters (better / equivalent / worse than the other algorithm)."""
    n_better, n_equal, n_worse = counts
    items = [("win", n_better, f"{who} meilleur"), ("eq", n_equal, "&Eacute;quivalent"), ("lose", n_worse, f"{who} moins bon")]
    segs = "".join(f'<div class="seg {k}" style="flex:{n}" title="{lab} : {n}">{n}</div>' for k, n, lab in items if n)
    cnts = ""
    for (k, n, lab), sub in zip(items, subs):
        extra = f'<div class="cd">{details[k]}</div>' if details and details.get(k) else ""
        cnts += (f'<div class="cnt"><span class="key {k}"></span><div><b>{lab}</b> dans <b>{plural(n, one, many)}</b>'
                 f'<div class="cd">{sub}</div>{extra}</div></div>')
    return (f'<div class="outcome"><h3>{title}</h3><div class="bar" role="img" aria-label="{esc(title)}">{segs}</div>'
            f'<div class="counts">{cnts}</div></div>')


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
    W, H, left, bottom, top = 340, 200, 34, 36, 24
    ph = H - bottom - top
    ymax = 3.0
    y_of = lambda v: top + ph * (1 - v / ymax)           # noqa: E731
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Rang moyen IGD, M = {m}">']
    for g in (0, 1, 2, 3):
        y = y_of(g)
        parts.append(f'<line class="gl" x1="{left}" y1="{y:.1f}" x2="{W - 6}" y2="{y:.1f}" stroke-width="1"/>'
                     f'<text class="t2" x="{left - 6}" y="{y + 4:.1f}" font-size="11" text-anchor="end">{g}</text>')
    slot = (W - 6 - left) / len(ALGOS)
    bw = 40
    for i, a in enumerate(ALGOS):
        cx = left + slot * (i + 0.5)
        r = ranks[a]
        y = y_of(r)
        parts.append(f'<path class="f-{a}" d="{column_path(cx - bw / 2, y, bw, y_of(0) - y)}">'
                     f"<title>{LABEL[a]} : rang moyen {fr(r, 2)} sur {n_prob} cas (M = {m})</title></path>"
                     f'<text class="t1" x="{cx:.1f}" y="{y - 6:.1f}" font-size="14" font-weight="700" '
                     f'text-anchor="middle">{fr(r, 2)}</text>'
                     f'<text class="t1" x="{cx:.1f}" y="{H - 14}" font-size="12.5" text-anchor="middle">{LABEL[a]}</text>')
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
            sep = " sep" if k == 0 else ""
            for kind, d, best in (("med", med, bm), ("mean", mean, bme)):
                is_best = d[a] == best
                cls = ("best" if is_best else "") + (sep if kind == "med" else "")
                cells.append(f'<td class="{cls.strip()}">{star(is_best)}{fr_sci(d[a])}</td>')
        for k, (a, b) in enumerate(pairs):
            res = duel(data[a], data[b])
            idx = {"a": 0, "b": 1, "=": 2}[res]
            totals[(a, b)][idx] += 1
            txt = (f"<b>{dot(a)}{LABEL[a]}</b>" if res == "a" else f"<b>{dot(b)}{LABEL[b]}</b>" if res == "b"
                   else '<span class="muted">&Eacute;quivalent</span>')
            cells.append(f'<td class="l{" sep" if k == 0 else ""}">{txt}</td>')
        rows.append((suite, "<tr>" + "".join(cells) + "</tr>"))
    body_rows, last = [], None
    for suite, tr in rows:
        if suite != last:
            body_rows.append(f'<tr class="grp"><td colspan="11">{"Famille DTLZ (DTLZ1&ndash;7)" if suite == "dtlz" else "Famille MaF (MaF1&ndash;7)"}</td></tr>')
            last = suite
        body_rows.append(tr)

    n_cases = len(cases)
    score = "".join(
        outcome(f"{dot(a)}{LABEL[a]} contre {dot(b)}{LABEL[b]}", LABEL[a], (t[0], t[2], t[1]), "cas", "cas",
                ("IGD significativement plus faible",
                 "diff&eacute;rence non significative",
                 "IGD significativement plus &eacute;lev&eacute;"))
        for (a, b), t in totals.items())

    rank_blocks = []
    ranks_out = {}
    for m in (3, 4):
        rk, n_prob = mean_ranks(cases, m)
        ranks_out[m] = rk
        rank_blocks.append(f'<div><div class="rt">{m} objectifs (M = {m})</div>'
                           f'<div class="rs">rang moyen sur {n_prob} probl&egrave;mes</div>'
                           f"{rank_chart(rk, n_prob, m)}</div>")

    body = f"""
<h1>Benchmarks DTLZ / MaF</h1>
<p class="lede">Comparaison de NSGA-III, QI-NSGA-III et MOEA/D sur {n_cases} probl&egrave;mes de test classiques &agrave; 3 et 4 objectifs,
avec le m&ecirc;me protocole pour les trois algorithmes.</p>

<details class="card"><summary><h2>Protocole</h2></summary>
<p class="cap">Ce qui a &eacute;t&eacute; ex&eacute;cut&eacute; et comment on compare les algorithmes.</p><ul>
<li><b>{n_cases} cas</b> : DTLZ1&ndash;4 et MaF1&ndash;7 &agrave; M = 3 et M = 4, DTLZ5&ndash;7 &agrave; M = 3 uniquement (M = nombre d&rsquo;objectifs).</li>
<li><b>Budget</b> d&rsquo;environ 30&nbsp;000 &eacute;valuations par ex&eacute;cution, 30 graines identiques pour les trois algorithmes.</li>
<li><b>Indicateur</b> : IGD, distance moyenne entre le front trouv&eacute; et le vrai front de Pareto, mesur&eacute;e sur le dernier ensemble non domin&eacute;
(<b>plus bas = meilleur</b>).</li>
<li><b>Comparaison deux &agrave; deux</b> : test de Mann-Whitney bilat&eacute;ral au seuil de 5&nbsp;%. Si la diff&eacute;rence est significative,
le meilleur est celui dont l&rsquo;IGD m&eacute;diane est la plus faible ; sinon les deux sont &laquo;&nbsp;&eacute;quivalents&nbsp;&raquo;.</li>
</ul></details>

<details class="card"><summary><h2>Qui est meilleur ? Comparaison deux &agrave; deux</h2></summary>
<p class="cap">Pour chacun des {n_cases} probl&egrave;mes, on compare les 30 ex&eacute;cutions de deux algorithmes.
&laquo;&nbsp;Meilleur&nbsp;&raquo; = IGD significativement plus faible (test de Mann-Whitney, seuil de 5&nbsp;%) ;
&laquo;&nbsp;&eacute;quivalent&nbsp;&raquo; = on ne peut pas d&eacute;partager les deux.</p>
{score}</details>

<details class="card"><summary><h2>Classement moyen</h2></summary>
<p class="cap">Pour chaque probl&egrave;me les algorithmes sont class&eacute;s de 1 (meilleur) &agrave; 3 (moins bon) selon l&rsquo;IGD moyenne ; on moyenne ensuite ces rangs.
Plus la barre est basse, meilleur est l&rsquo;algorithme.</p>
{legend(ALGOS)}
<div class="rank">{"".join(rank_blocks)}</div></details>

<details class="card"><summary><h2>R&eacute;sultats d&eacute;taill&eacute;s par probl&egrave;me</h2></summary>
<p class="cap">IGD de chaque algorithme sur 30 ex&eacute;cutions (m&eacute;diane et moyenne), puis le r&eacute;sultat du test pour chaque duel.</p>
<div class="key-line"><span><b>&#9733;</b> = meilleure valeur de la ligne (IGD la plus faible parmi les trois algorithmes)</span>
<span><b>Duel</b> : algorithme significativement meilleur (Mann-Whitney, 5&nbsp;%), ou &laquo;&nbsp;&Eacute;quivalent&nbsp;&raquo;</span></div>
<div class="twrap scroll"><table class="dense">
<thead><tr><th class="l" rowspan="2">Probl&egrave;me</th><th rowspan="2">M</th>
<th colspan="2" class="sep c">{dot('nsga3')}NSGA-III</th><th colspan="2" class="sep c">{dot('qinsga3')}QI-NSGA-III</th>
<th colspan="2" class="sep c">{dot('moead')}MOEA/D</th>
<th class="l sep" rowspan="2">Duel<br>QI-NSGA-III vs NSGA-III</th><th class="l" rowspan="2">Duel<br>QI-NSGA-III vs MOEA/D</th>
<th class="l" rowspan="2">Duel<br>NSGA-III vs MOEA/D</th></tr>
<tr class="h2"><th class="sep">m&eacute;diane</th><th>moyenne</th><th class="sep">m&eacute;diane</th><th>moyenne</th>
<th class="sep">m&eacute;diane</th><th>moyenne</th></tr></thead>
<tbody>{"".join(body_rows)}</tbody></table></div></details>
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
    W, H, L, R, T, B = 1000, 380, 62, 130, 16, 56
    pw, ph = W - L - R, H - T - B
    n = len(sizes)
    x_of = lambda i: L + pw * (i + 0.5) / n               # noqa: E731
    y_of = lambda v: T + ph * (1 - v / 0.9)               # noqa: E731
    p = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Hypervolume moyen en fonction du nombre de clients">']
    for g in (0, 0.2, 0.4, 0.6, 0.8):
        y = y_of(g)
        p.append(f'<line class="gl" x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke-width="1"/>'
                 f'<text class="t2" x="{L - 10}" y="{y + 5:.1f}" font-size="14" text-anchor="end">{fr(g, 1)}</text>')
    for i, s in enumerate(sizes):
        p.append(f'<text class="t2" x="{x_of(i):.1f}" y="{H - B + 22}" font-size="14" text-anchor="middle">{s}</text>')
    p.append(f'<text class="t2" x="{L + pw / 2:.0f}" y="{H - 8}" font-size="14" text-anchor="middle">'
             f"Nombre de clients (une position par instance, axe non proportionnel)</text>"
             f'<text class="t2" transform="translate(16 {T + ph / 2:.0f}) rotate(-90)" font-size="14" '
             f'text-anchor="middle">Hypervolume normalis&eacute; moyen</text>')
    ends = {}
    for algo, pts in series.items():
        d = " ".join(f"{'M' if k == 0 else 'L'}{x_of(i):.1f},{y_of(v):.1f}" for k, (i, v, _, _) in enumerate(pts))
        p.append(f'<path class="s-{algo}" d="{d}" fill="none" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
        ends[algo] = pts[-1]
    for algo, pts in series.items():
        for i, v, sd, runs in pts:
            p.append(f'<circle class="f-{algo} ring" cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="5" stroke-width="2">'
                     f"<title>{LABEL[algo]}, {sizes[i]} clients : HV {fr(v, 4)} (&plusmn; {fr(sd, 4)}, {runs} ex&eacute;cutions)</title></circle>")
    # direct labels at the right end, nudged apart when the two ends are close
    ys = {a: y_of(e[1]) for a, e in ends.items()}
    a_hi, a_lo = sorted(ys, key=ys.get)
    if ys[a_lo] - ys[a_hi] < 20:
        mid = (ys[a_lo] + ys[a_hi]) / 2
        ys[a_hi], ys[a_lo] = mid - 10, mid + 10
    for a, y in ys.items():
        p.append(f'<text class="t1" x="{W - R + 14}" y="{y + 5:.1f}" font-size="14.5" font-weight="700">{LABEL[a]}</text>')
    p.append("</svg>")
    return "".join(p)


def verdict(p, hv_n, hv_q):
    if p is None:
        return '<span class="muted">&mdash;</span>'
    if p < ALPHA:
        return ('<span class="badge b-win">QI-NSGA-III meilleur</span>' if hv_q > hv_n
                else '<span class="badge b-lose">NSGA-III meilleur</span>')
    return '<span class="badge b-eq">&Eacute;quivalent</span>'


OBJ_NAME = {"f1": "co&ucirc;t logistique", "f2": "&eacute;missions CO&#8322;", "f3": "dur&eacute;e des tourn&eacute;es",
            "f4": "fonds de roulement"}


def verdict_low(p, a_n, a_q):
    """Same wording as verdict(), for a metric where lower is better."""
    if p is None:
        return '<span class="muted">&mdash;</span>'
    if p < ALPHA:
        return ('<span class="badge b-win">QI-NSGA-III meilleur</span>' if a_q < a_n
                else '<span class="badge b-lose">NSGA-III meilleur</span>')
    return '<span class="badge b-eq">&Eacute;quivalent</span>'


DIST_METRICS = (
    ("igd", "IGD", "Distance g&eacute;n&eacute;rationnelle invers&eacute;e (IGD)",
     "Distance moyenne de chaque point du front de r&eacute;f&eacute;rence au point le plus proche du front de l&rsquo;algorithme : "
     "mesure &agrave; la fois la convergence et la couverture du front."),
    ("gd", "GD", "Distance g&eacute;n&eacute;rationnelle (GD)",
     "Distance moyenne de chaque point du front de l&rsquo;algorithme au point le plus proche du front de r&eacute;f&eacute;rence : "
     "mesure la convergence (proximit&eacute; du front de r&eacute;f&eacute;rence)."),
    ("sp", "Spacing", "Espacement (Spacing)",
     "&Eacute;cart-type des distances de chaque point &agrave; son voisin le plus proche sur le front de l&rsquo;algorithme : "
     "mesure la r&eacute;gularit&eacute; de la r&eacute;partition des points, sans r&eacute;f&eacute;rence."),
)


def build_distance_sections(summ, done):
    """One section per metric (IGD, GD, Spacing; lower is better) from the campaign summary."""
    out = []
    for col, short, title, meaning in DIST_METRICS:
        rows, counts = [], {"QI": [], "EQ": [], "NSGA": []}
        for n in done:
            sn, sq = summ[n, "nsga3"], summ[n, "qinsga3"]
            if sn[f"{col}_mean"] == "" or sq[f"{col}_mean"] == "":
                continue
            vn, vq = float(sn[f"{col}_mean"]), float(sq[f"{col}_mean"])
            p = float(sn[f"{col}_wilcoxon_p"]) if sn[f"{col}_wilcoxon_p"] else None
            best = min(vn, vq)
            counts["QI" if (p is not None and p < ALPHA and vq < vn) else "NSGA" if (
                p is not None and p < ALPHA) else "EQ"].append(n)
            rows.append(
                f'<tr><td><b>{n}</b></td>'
                f'<td class="sep{" best" if vn == best else ""}">{star(vn == best)}{fr(vn, 4)} <span class="muted">&plusmn; {fr(float(sn[f"{col}_std"]), 4)}</span></td>'
                f'<td class="{"best" if vq == best else ""}">{star(vq == best)}{fr(vq, 4)} <span class="muted">&plusmn; {fr(float(sq[f"{col}_std"]), 4)}</span></td>'
                f'<td class="sep">{fr_p(p)}</td><td class="l sep">{verdict_low(p, vn, vq)}</td></tr>')

        def ranges(lst):
            return "tailles : " + ", ".join(map(str, lst)) if lst else ""

        lab = f"{short} significativement"
        verdict_html = outcome(
            f"{dot('qinsga3')}QI-NSGA-III contre {dot('nsga3')}NSGA-III &mdash; {short}", "QI-NSGA-III",
            (len(counts["QI"]), len(counts["EQ"]), len(counts["NSGA"])), "taille", "tailles",
            (f"{lab} plus faible", "diff&eacute;rence non significative", f"{lab} plus &eacute;lev&eacute;"),
            {"win": ranges(counts["QI"]), "eq": ranges(counts["EQ"]), "lose": ranges(counts["NSGA"])})
        out.append(f"""
<details class="card"><summary><h2>{title} selon la taille d&rsquo;instance</h2></summary>
<p class="cap">{meaning} Plus la valeur est faible, meilleur est le front. Le front de r&eacute;f&eacute;rence est l&rsquo;union des solutions non domin&eacute;es des deux algorithmes (toutes graines),
car le vrai front de Pareto de l&rsquo;IRP est inconnu ; valeurs normalis&eacute;es comme l&rsquo;hypervolume.</p>
{verdict_html}
<div class="key-line"><span><b>&#9733;</b> = meilleure valeur moyenne de la ligne (la plus faible)</span></div>
<div class="twrap"><table>
<thead><tr><th rowspan="2">Clients</th><th colspan="2" class="sep c">{short} moyen &plusmn; &eacute;cart-type</th>
<th class="sep" rowspan="2">p<br>(Wilcoxon)</th><th class="l sep" rowspan="2">Conclusion</th></tr>
<tr class="h2"><th class="sep">{dot('nsga3')}NSGA-III</th><th>{dot('qinsga3')}QI-NSGA-III</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></details>
""")
    return "".join(out)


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
            f'<td class="sep{" best" if hn == best_hv else ""}">{star(hn == best_hv)}{fr(hn, 4)} <span class="muted">&plusmn; {fr(float(sn["hv_std"]), 4)}</span></td>'
            f'<td class="{"best" if hq == best_hv else ""}">{star(hq == best_hv)}{fr(hq, 4)} <span class="muted">&plusmn; {fr(float(sq["hv_std"]), 4)}</span></td>'
            f'<td class="sep">{fr_p(p)}</td><td>{wins} sur {paired}</td>'
            f'<td class="sep">{fr_time(sn["time_mean_s"])}</td><td>{fr_time(sq["time_mean_s"])}</td>'
            f'<td class="l sep">{v}</td></tr>')

    qi_sizes = [n for n in done if verdicts[n] == "QI"]
    eq_sizes = [n for n in done if verdicts[n] == "EQ"]
    nsga_sizes = [n for n in done if verdicts[n] == "NSGA"]

    def ranges(lst):
        return "tailles : " + ", ".join(map(str, lst)) if lst else ""

    verdict_html = outcome(
        f"{dot('qinsga3')}QI-NSGA-III contre {dot('nsga3')}NSGA-III &mdash; {len(done)} tailles d&rsquo;instance", "QI-NSGA-III",
        (len(qi_sizes), len(eq_sizes), len(nsga_sizes)), "taille", "tailles",
        ("hypervolume significativement plus &eacute;lev&eacute;", "diff&eacute;rence non significative",
         "hypervolume significativement plus faible"),
        {"win": ranges(qi_sizes), "eq": ranges(eq_sizes), "lose": ranges(nsga_sizes)})

    # CPLEX validation, grouped by instance size
    cplex = read_cplex()
    cpx_rows, last_n = [], None
    for r in cplex:
        n, obj = int(r["clients"]), r["objective"]
        if n != last_n:
            cpx_rows.append(f'<tr class="grp"><td colspan="9">{n} clients</td></tr>')
            last_n = n
        optimal = r["status"].startswith("integer optimal")
        value = float(r["value"])
        status = ('<span class="badge b-win">optimal prouv&eacute;</span>' if optimal else
                  f'<span class="badge b-eq">non prouv&eacute;</span> <br><span class="muted">&eacute;cart de borne {fr(float(r["gap_pct"]), 2)}&nbsp;%</span>')
        cells = [f'<td class="l"><b>{obj}</b> <span class="muted">{OBJ_NAME[obj]}</span></td><td>{int(r["n_vars"])}</td>',
                 f'<td class="sep">{fr(value, 4)}</td>',
                 f'<td class="l st-col">{status}</td>',
                 f'<td>{fr_time(r["time_s"])}</td>']
        for algo in ("nsga3", "qinsga3"):
            s = summ.get((n, algo))
            if s and s.get(f"best_{obj}") and s.get(f"gap_{obj}_pct"):
                cells.append(f'<td class="sep">{fr(float(s[f"best_{obj}"]), 4)}</td><td>{fr(float(s[f"gap_{obj}_pct"]), 2)}&nbsp;%</td>')
            else:
                cells.append('<td class="sep">&mdash;</td><td>&mdash;</td>')
        cpx_rows.append("<tr>" + "".join(cells) + "</tr>")

    # instances
    inst_rows = []
    for n in MAIN_SIZES:
        info = instance_info(n)
        runs = f'{summ[n, "nsga3"]["runs"]} + {summ[n, "qinsga3"]["runs"]}' if n in done else "&mdash;"
        inst_rows.append(f'<tr><td><b>{n}</b></td><td>{info["periods"]}</td><td>{info["trucks"]}</td>'
                         f'<td>{info["frigo"]}</td><td>{info["trucks"] - info["frigo"]}</td><td>{info["q"]}</td>'
                         f'<td>{runs}</td></tr>')

    dist_html = build_distance_sections(summ, done)
    first_seeds = summ[done[0], "nsga3"]["runs"]
    n_big = [n for n in done if summ[n, "nsga3"]["runs"] != first_seeds]
    body = f"""
<h1>IRP multi-objectifs : NSGA-III vs QI-NSGA-III</h1>
<p class="lede">Campagne sur des instances de {done[0]} &agrave; {done[-1]} clients : hypervolume, IGD, GD, espacement, temps de calcul et validation par CPLEX.</p>

<details class="card"><summary><h2>M&eacute;thode</h2></summary>
<p class="cap">Les deux algorithmes sont ex&eacute;cut&eacute;s dans les m&ecirc;mes conditions et compar&eacute;s sur les m&ecirc;mes graines.</p><ul>
<li><b>Budget</b> : population 200 &times; 300 g&eacute;n&eacute;rations = 60&nbsp;000 &eacute;valuations, identique pour les deux algorithmes.</li>
<li><b>Graines</b> : {first_seeds} par instance ({"20 &agrave; partir de " + str(n_big[0]) + " clients" if n_big else "toutes identiques"}, ex&eacute;cutions de plusieurs heures).</li>
<li><b>Indicateurs</b> : HV (<b>plus haut = meilleur</b>) ; IGD, GD et espacement (<b>plus bas = meilleur</b>). Front de r&eacute;f&eacute;rence de l&rsquo;IGD et du GD : les meilleures solutions des deux algorithmes r&eacute;unies.</li>
<li><b>Test</b> : Wilcoxon appari&eacute; sur les graines communes, pour chaque indicateur, seuil p &lt; 0,05. &laquo;&nbsp;QI-NSGA-III meilleur&nbsp;&raquo; = p &lt; 0,05 et meilleure valeur moyenne de l&rsquo;indicateur ; sinon &laquo;&nbsp;&eacute;quivalent&nbsp;&raquo;.</li>
</ul>
<div class="note">Les probabilit&eacute;s des Q-bits restent proches de 0,5 au cours des ex&eacute;cutions : le gain observ&eacute; provient principalement du croisement par blocs.</div>
</details>

<details class="card"><summary><h2>Bilan global</h2></summary>
<p class="cap">Pour chaque taille d&rsquo;instance, on compare l&rsquo;hypervolume des deux algorithmes (test de Wilcoxon, seuil de 5&nbsp;%).
&laquo;&nbsp;Meilleur&nbsp;&raquo; = hypervolume significativement plus &eacute;lev&eacute; ; &laquo;&nbsp;&eacute;quivalent&nbsp;&raquo; = on ne peut pas d&eacute;partager les deux.</p>
{verdict_html}</details>

<details class="card"><summary><h2>Hypervolume selon le nombre de clients</h2></summary>
<p class="cap">Hypervolume moyen de chaque algorithme pour chaque taille d&rsquo;instance : plus la courbe est haute, meilleur est l&rsquo;algorithme.
Survoler un point donne la valeur et l&rsquo;&eacute;cart-type.</p>
{legend(("nsga3", "qinsga3"))}
{line_chart(done, series)}
<p class="small">Moyenne sur les ex&eacute;cutions (30 jusqu&rsquo;&agrave; 300 clients, 20 ensuite).</p></details>

<details class="card"><summary><h2>R&eacute;sultats par taille d&rsquo;instance</h2></summary>
<p class="cap">Hypervolume moyen &plusmn; &eacute;cart-type sur les ex&eacute;cutions, valeur p du test, nombre de graines o&ugrave; QI-NSGA-III fait mieux que NSGA-III, temps de calcul et conclusion.</p>
<div class="key-line"><span><b>&#9733;</b> = meilleur hypervolume moyen de la ligne (le plus &eacute;lev&eacute;)</span>
<span><b>Graines favorables &agrave; QI-NSGA-III</b> : graines o&ugrave; son HV est strictement sup&eacute;rieur &agrave; celui de NSGA-III, sur le total de graines communes</span></div>
<div class="twrap"><table>
<thead><tr><th rowspan="2">Clients</th><th rowspan="2">Ex&eacute;cutions par algorithme</th>
<th colspan="2" class="sep c">Hypervolume moyen &plusmn; &eacute;cart-type</th><th class="sep" rowspan="2">p<br>(Wilcoxon)</th>
<th rowspan="2">Graines favorables &agrave; QI-NSGA-III</th>
<th colspan="2" class="sep c">Temps moyen par ex&eacute;cution</th><th class="l sep" rowspan="2">Conclusion</th></tr>
<tr class="h2"><th class="sep">{dot('nsga3')}NSGA-III</th><th>{dot('qinsga3')}QI-NSGA-III</th>
<th class="sep">{dot('nsga3')}NSGA-III</th><th>{dot('qinsga3')}QI-NSGA-III</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></details>
{dist_html}
<details class="card"><summary><h2>Validation par CPLEX (optimisation mono-objectif de chaque objectif)</h2></summary>
<p class="cap">&Eacute;cart = (meilleure valeur trouv&eacute;e par l&rsquo;algorithme &minus; valeur CPLEX) / valeur CPLEX ; 0&nbsp;% = l&rsquo;algorithme retrouve l&rsquo;optimum.</p>
<div class="twrap scroll"><table class="compact dense">
<thead><tr><th class="l" rowspan="2">Objectif</th><th rowspan="2">Variables</th>
<th colspan="3" class="sep c">CPLEX</th><th colspan="2" class="sep c">{dot('nsga3')}NSGA-III</th><th colspan="2" class="sep c">{dot('qinsga3')}QI-NSGA-III</th></tr>
<tr class="h2"><th class="sep">Valeur</th><th class="l">Statut</th><th>Temps</th>
<th class="sep">Meilleure valeur</th><th>&Eacute;cart &agrave; CPLEX</th><th class="sep">Meilleure valeur</th><th>&Eacute;cart &agrave; CPLEX</th></tr></thead>
<tbody>{"".join(cpx_rows)}</tbody></table></div>
<p class="small">La meilleure valeur est prise sur toutes les graines. Au-del&agrave; de 25 clients (et pour f1 &agrave; 25 clients) CPLEX ne donne pas de valeur : pas de r&eacute;f&eacute;rence exacte.</p></details>

<details class="card"><summary><h2>Instances de la campagne</h2></summary>
<p class="cap">Taille et ressources de chaque instance (camions frigorifiques = transport de produits sous temp&eacute;rature dirig&eacute;e).</p>
<div class="twrap"><table>
<thead><tr><th>Clients</th><th>P&eacute;riodes</th><th>Camions</th><th>dont frigorifiques</th><th>non frigorifiques</th>
<th>Capacit&eacute; Q</th><th>Ex&eacute;cutions (NSGA-III + QI-NSGA-III)</th></tr></thead>
<tbody>{"".join(inst_rows)}</tbody></table></div></details>
"""
    return page("IRP — NSGA-III vs QI-NSGA-III", body), verdicts, pending


def build_index():
    body = """
<h1>R&eacute;sultats &mdash; optimisation multi-objectifs de l&rsquo;IRP</h1>
<p class="lede">Choisissez la page &agrave; consulter.</p>
<div class="links">
<a href="BENCHMARKS_DTLZ_MaF_RESULTATS.html"><b>Benchmarks DTLZ / MaF</b>IGD sur 25 cas de test, comparaison deux &agrave; deux (Mann-Whitney) et rang moyen des trois algorithmes.</a>
<a href="IRP_RESULTATS.html"><b>Campagne IRP (3 &agrave; 700 clients)</b>Hypervolume, IGD, GD et espacement NSGA-III vs QI-NSGA-III par taille d&rsquo;instance, validation CPLEX, description des instances.</a>
</div>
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
