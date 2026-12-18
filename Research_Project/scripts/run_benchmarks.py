"""NSGA-III, QI-NSGA-III and MOEA/D on the DTLZ1-7 and MaF1-7 test problems.

Protocol (Cui et al. 2025, Table 2), identical for the three algorithms:
  * M = 3 and 4 objectives (DTLZ5-7: M = 3 only, no reference front at M = 4);
  * Das-Dennis directions p = 12 (M = 3, H = 91) and p = 7 (M = 4, H = 120);
    population = H rounded up to a multiple of 4 (NSGA-III, QI-NSGA-III),
    = H for MOEA/D (one individual per subproblem);
  * budget 30,000 evaluations; SBX p_c = 1.0, eta 20; PM 1/n_var, eta 20;
  * 30 seeds, the same for every algorithm;
  * final front = non-dominated set of the last population (same rule for all);
  * IGD to the true Pareto front (Das-Dennis p = 140 for M = 3, 37 for M = 4).
QI-NSGA-III (solvers/qinsga3/algorithm.py) has the same settings as NSGA-III;
on these problems its quantum block crossover uses one block (one Q-bit) per
variable.

Writes benchmarks/{dtlz,maf}/<algo>/igd_<problem>_M<m>.csv (run, seed, igd),
read by the web app. Existing files are skipped: delete them to recompute.

Usage:
    python -m scripts.run_benchmarks --workers 5
"""
import argparse
import csv
import os
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

SEEDS = [42, 137, 271, 491, 613, 733, 857, 977, 1009, 1123,
         1249, 1373, 1499, 1609, 1733, 1871, 1997, 2113, 2237, 2351,
         2467, 2593, 2711, 2837, 2953, 3079, 3191, 3313, 3433, 3557]
ALGOS = ("nsga3", "qinsga3", "moead")
PARTITIONS = {3: 12, 4: 7}
TRUE_FRONT_PARTITIONS = {3: 140, 4: 37}
BUDGET = 30000
DTLZ_K = {"DTLZ1": 5, "DTLZ2": 10, "DTLZ3": 10, "DTLZ4": 10, "DTLZ5": 10, "DTLZ6": 10, "DTLZ7": 20}
SUITES = {
    "dtlz": [(p, m) for p in DTLZ_K for m in ((3,) if p in ("DTLZ5", "DTLZ6", "DTLZ7") else (3, 4))],
    "maf": [(f"MaF{i}", m) for i in range(1, 8) for m in (3, 4)],
}


def get_problem(suite, name, m):
    if suite == "dtlz":
        from pymoo.problems import get_problem as pymoo_problem
        return pymoo_problem(name.lower(), n_var=m + DTLZ_K[name] - 1, n_obj=m)
    from scripts.maf_problems import get_maf_problem
    return get_maf_problem(name, m)


def true_front(problem):
    from pymoo.util.ref_dirs import get_reference_directions
    ref = get_reference_directions("das-dennis", problem.n_obj,
                                   n_partitions=TRUE_FRONT_PARTITIONS[problem.n_obj])
    try:
        return problem.pareto_front(ref_dirs=ref)
    except TypeError:
        return problem.pareto_front()


def final_front(F):
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    return F[NonDominatedSorting().do(F, only_non_dominated_front=True)]


def run_one(job):
    suite, name, m, algo, seed = job
    from pymoo.indicators.igd import IGD
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from pymoo.util.ref_dirs import get_reference_directions

    problem = get_problem(suite, name, m)
    ref_dirs = get_reference_directions("das-dennis", m, n_partitions=PARTITIONS[m])
    h = len(ref_dirs)
    pop = h + (4 - h % 4) % 4
    crossover, mutation = SBX(prob=1.0, eta=20), PM(prob=1.0, prob_var=1.0 / problem.n_var, eta=20)
    t0 = time.time()
    if algo in ("nsga3", "qinsga3"):
        from pymoo.algorithms.moo.nsga3 import NSGA3
        from solvers.qinsga3.algorithm import QINSGA3
        cls = NSGA3 if algo == "nsga3" else QINSGA3
        res = minimize(problem, cls(pop_size=pop, ref_dirs=ref_dirs, sampling=FloatRandomSampling(),
                                    crossover=crossover, mutation=mutation),
                       get_termination("n_eval", BUDGET), seed=seed, verbose=False)
        F = res.pop.get("F")
    else:
        from solvers.moead._constrained_moead import ConstrainedMOEAD
        from solvers.moead._normalized_decomposition import NormalizedTchebycheff
        res = minimize(problem, ConstrainedMOEAD(ref_dirs=ref_dirs, decomposition=NormalizedTchebycheff(),
                                                 sampling=FloatRandomSampling(),
                                                 crossover=crossover, mutation=mutation),
                       get_termination("n_eval", BUDGET), seed=seed, verbose=False)
        F = res.pop.get("F")
    igd = float(IGD(true_front(problem))(final_front(np.asarray(F, dtype=float))))
    return job, igd, time.time() - t0


OUT_ROOT = os.path.join(BASE_DIR, "benchmarks")


def out_path(suite, algo, name, m):
    return os.path.join(OUT_ROOT, suite, algo, f"igd_{name}_M{m}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--algos", default=",".join(ALGOS))
    ap.add_argument("--out", default=None, help="output root (default benchmarks/)")
    args = ap.parse_args()
    global OUT_ROOT
    if args.out:
        OUT_ROOT = os.path.abspath(args.out)
    algos = args.algos.split(",")
    from multiprocessing import Pool
    todo = [(suite, name, m, algo) for suite, probs in SUITES.items() for name, m in probs
            for algo in algos if not os.path.exists(out_path(suite, algo, name, m))]
    jobs = [key + (seed,) for key in todo for seed in SEEDS]
    print(f"{len(todo)} problem/algorithm pairs, {len(jobs)} runs, {args.workers} in parallel", flush=True)
    results = {key: {} for key in todo}
    with Pool(args.workers) as pool:
        for (suite, name, m, algo, seed), igd, sec in pool.imap_unordered(run_one, jobs):
            key = (suite, name, m, algo)
            results[key][seed] = igd
            if len(results[key]) == len(SEEDS):
                path = out_path(suite, algo, name, m)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(["run", "seed", "igd"])
                    for i, s in enumerate(SEEDS, 1):
                        writer.writerow([i, s, round(results[key][s], 6)])
                vals = np.array(list(results[key].values()))
                print(f"{time.strftime('%d/%m %H:%M')} {name:6s} M{m} {algo:8s} "
                      f"IGD median {np.median(vals):.4g} mean {vals.mean():.4g}", flush=True)


if __name__ == "__main__":
    main()
