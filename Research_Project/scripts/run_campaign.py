"""NSGA-III vs QI-NSGA-III on the instances of the main series (CAMPAIGN_SIZES).

Both algorithms run with the same settings as their own main.py (pop 200,
165 Das-Dennis directions, budget 200 x 300 = 60,000 evaluations, SBX 0.9/20,
PM 1/D/20, serial evaluation), the same seeds, the same final-front rule
(feasible non-dominated set of the last population) and the same final
repair (delivery shift, then non-dominance re-filter). Duplicate objective
vectors are removed from each front.

One JSON per run in results/campaign/<n>/<algo>_seed<seed>.json, written
when the run ends: an interrupted campaign resumes where it stopped.

Usage:
    python -m scripts.run_campaign run --workers 10
        # 30 seeds per instance (20 from 400 clients on), smallest instances first
        # (every instance of the series, 3 to 800 clients)
    python -m scripts.run_campaign analyse
        # results/campaign/summary.csv: HV, GD, IGD, Spacing per run (normalised on
        # the union of every front of the instance; GD/IGD against its non-dominated
        # set), Wilcoxon p-values, gap to CPLEX
"""
import argparse
import csv
import json
import os
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")          # one core per run: runs go in parallel

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from scripts.generate_synthetic_instances import SIZES    # noqa: E402
from solvers.nsga3.main import SEEDS                      # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "results", "campaign")
CPLEX_CSV = os.path.join(BASE_DIR, "benchmarks", "cplex", "validation.csv")
ALGOS = ("nsga3", "qinsga3")
POP, N_GEN, N_PARTITIONS = 200, 300, 8
N_SEEDS = 30
N_SEEDS_LARGE = 20                 # from LARGE_FROM clients on (runs of several hours each)
LARGE_FROM = 400
CAMPAIGN_SIZES = SIZES


def seeds_for(n):
    return SEEDS[:N_SEEDS_LARGE if n >= LARGE_FROM else N_SEEDS]


def run_path(n, algo, seed):
    return os.path.join(OUT_DIR, str(n), f"{algo}_seed{seed}.json")


# ── One run ───────────────────────────────────────────────────────────────────

def _search(algo, sets_, params_, seed):
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from pymoo.util.ref_dirs import get_reference_directions
    from solvers.nsga3.main import _final_front, make_algorithm
    from solvers.nsga3.problem import IRPProblem
    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=N_PARTITIONS)
    pop = max(POP, len(ref_dirs))
    res = minimize(IRPProblem(sets_, params_), make_algorithm(algo, sets_, pop, ref_dirs),
                   get_termination("n_eval", pop * N_GEN), seed=seed, verbose=False)
    return _final_front(res.pop), int(res.algorithm.evaluator.n_eval)


def run_one(job):
    n, algo, seed = job
    from models.parameters import load_instance
    from solvers.nsga3.report_builder import _evaluate_pareto
    sets_, params_ = load_instance(os.path.join(BASE_DIR, "data", f"instance_{n}_clients.json"))
    t0 = time.time()
    X, n_evals = _search(algo, sets_, params_, seed)
    search_s = time.time() - t0
    F = np.empty((0, 4))
    if X is not None and len(X):
        sols = _evaluate_pareto(X, sets_, params_, {}, repair=True)["solutions"]
        F = np.unique(np.array([[s["objectives"][k] for k in ("f1", "f2", "f3", "f4")]
                                for s in sols]), axis=0)
    out = {"clients": n, "algo": algo, "seed": seed, "n_evals": n_evals,
           "search_s": round(search_s, 1), "total_s": round(time.time() - t0, 1), "F": F.tolist()}
    path = run_path(n, algo, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    os.replace(path + ".tmp", path)
    return f"{n:4d} clients {algo:8s} seed {seed:5d}: front {len(F):3d}  {out['total_s']:8.1f}s"


def run(workers):
    from multiprocessing import Pool
    jobs = [(n, algo, seed) for n in CAMPAIGN_SIZES for seed in seeds_for(n) for algo in ALGOS
            if not os.path.exists(run_path(n, algo, seed))]
    print(f"{len(jobs)} runs to do, {workers} in parallel", flush=True)
    with Pool(workers, maxtasksperchild=1) as pool:
        for line in pool.imap(run_one, jobs):
            print(time.strftime("%d/%m %H:%M "), line, flush=True)


# ── Analysis ──────────────────────────────────────────────────────────────────

def _cplex_reference():
    """{(n, objective): (value, proven optimal)} from the CPLEX validation."""
    ref = {}
    if os.path.exists(CPLEX_CSV):
        with open(CPLEX_CSV, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["value"]:
                    ref[int(row["clients"]), row["objective"]] = (
                        float(row["value"]), row["status"].startswith("integer optimal"))
    return ref


def analyse():
    from scipy.stats import wilcoxon
    from solvers.nsga3.metrics import normalised_distance_metrics, normalised_hv
    cplex = _cplex_reference()
    rows = []
    for n in CAMPAIGN_SIZES:
        runs = {}
        for algo in ALGOS:
            for seed in seeds_for(n):
                path = run_path(n, algo, seed)
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as fh:
                        runs[algo, seed] = json.load(fh)
        fronts = {key: np.array(r["F"]) for key, r in runs.items()}
        if not any(len(F) for F in fronts.values()):
            continue
        hv_of = normalised_hv(fronts)
        dm_of = normalised_distance_metrics(fronts)
        paired = [s for s in seeds_for(n) if all((a, s) in runs for a in ALGOS)]
        p = ""
        if len(paired) >= 5:
            a, b = [hv_of["nsga3", s] for s in paired], [hv_of["qinsga3", s] for s in paired]
            if any(x != y for x, y in zip(a, b)):
                p = float(f"{wilcoxon(a, b).pvalue:.3g}")
        dist_p = {}
        for key in ("GD", "IGD", "Spacing"):
            pairs = [(dm_of["nsga3", s][key], dm_of["qinsga3", s][key]) for s in paired]
            pairs = [(x, y) for x, y in pairs if not (np.isnan(x) or np.isnan(y))]
            dist_p[key] = ""
            if len(pairs) >= 5 and any(x != y for x, y in pairs):
                dist_p[key] = float(f"{wilcoxon([x for x, _ in pairs], [y for _, y in pairs]).pvalue:.3g}")
        for algo in ALGOS:
            mine = [(s, runs[algo, s]) for s in seeds_for(n) if (algo, s) in runs]
            if not mine:
                continue
            vals = np.array([hv_of[algo, s] for s, _ in mine])
            row = {"clients": n, "algo": algo, "runs": len(mine), "hv_mean": round(vals.mean(), 4),
                   "hv_std": round(vals.std(ddof=1), 4) if len(vals) > 1 else 0.0, "wilcoxon_p": p}
            for col, key in (("gd", "GD"), ("igd", "IGD"), ("sp", "Spacing")):
                v = np.array([dm_of[algo, s][key] for s, _ in mine])
                v = v[~np.isnan(v)]                # empty fronts have no GD/IGD/Spacing
                row[f"{col}_mean"] = round(float(v.mean()), 6) if len(v) else ""
                row[f"{col}_std"] = round(float(v.std(ddof=1)), 6) if len(v) > 1 else 0.0 if len(v) else ""
                row[f"{col}_wilcoxon_p"] = dist_p[key]
            row |= {"front_mean": round(np.mean([len(r["F"]) for _, r in mine]), 1),
                    "time_mean_s": round(np.mean([r["total_s"] for _, r in mine]), 1)}
            feasible = [np.array(r["F"]) for _, r in mine if r["F"]]
            if not feasible:          # no run of this algorithm found a feasible front
                rows.append(row)
                continue
            best = np.vstack(feasible).min(axis=0)
            for j, obj in enumerate(("f1", "f2", "f3", "f4")):
                row[f"best_{obj}"] = round(float(best[j]), 4)
                if (n, obj) in cplex:
                    value, optimal = cplex[n, obj]
                    row[f"gap_{obj}_pct"] = round(100 * (best[j] - value) / abs(value), 2)
                    row[f"cplex_{obj}"] = f"{value}{'' if optimal else ' (not proven)'}"
            rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['clients']:4d} {r['algo']:8s} runs={r['runs']:2d} HV={r['hv_mean']:.4f}±{r['hv_std']:.4f} "
              f"p={r['wilcoxon_p']!s:7s} front={r['front_mean']:6.1f} t={r['time_mean_s']:8.1f}s")
    print(f"written {os.path.relpath(path, BASE_DIR)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "analyse"))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    run(args.workers) if args.command == "run" else analyse()


if __name__ == "__main__":
    main()
