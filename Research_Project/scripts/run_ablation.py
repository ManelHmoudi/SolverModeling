"""Ablation of QI-NSGA-III's one component: the share of offspring made by
block crossover (the rest by SBX). block_share = 0 is pymoo's NSGA-III,
0.5 is QI-NSGA-III, 1 is block crossover alone.

Same evaluation budget, seeds, instance, population, mutation and final-front
rule for every variant (feasible non-dominated set of the last population,
no repair). Hypervolume on objectives normalised with the ideal/nadir of the
union of all final fronts of the instance, reference point 1.1, divided by
1.1^4. Wilcoxon signed-rank tests compare each variant with 0.5, paired by seed.

Usage:
    python -m scripts.run_ablation --instance data/instance_100_clients.json --seeds 10
Writes results/ablation_<instance>.csv and prints a summary table.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from pymoo.indicators.hv import HV                               # noqa: E402
from pymoo.optimize import minimize                              # noqa: E402
from pymoo.termination import get_termination                    # noqa: E402
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting  # noqa: E402
from pymoo.util.ref_dirs import get_reference_directions         # noqa: E402
from scipy.stats import wilcoxon                                 # noqa: E402

from models.parameters import load_instance                      # noqa: E402
from solvers.nsga3.main import SEEDS, N_PARTITIONS, make_algorithm  # noqa: E402
from solvers.nsga3.problem import IRPProblem                     # noqa: E402

SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)


def run_variant(share, sets_, params_, ref_dirs, pop, n_gen, seed):
    algo = make_algorithm("qinsga3", sets_, pop, ref_dirs)
    algo.block_share = share
    res = minimize(IRPProblem(sets_, params_), algo, get_termination("n_eval", pop * n_gen),
                   seed=seed, verbose=False)
    F, G = res.pop.get("F"), res.pop.get("G")
    F = F[np.maximum(G, 0).sum(axis=1) <= 1e-9]
    if len(F):
        F = F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
    return np.atleast_2d(F) if len(F) else np.empty((0, 4)), int(res.algorithm.evaluator.n_eval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--gen", type=int, default=300)
    ap.add_argument("--pop", type=int, default=200)
    args = ap.parse_args()

    sets_, params_ = load_instance(args.instance)
    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=N_PARTITIONS)
    pop = max(args.pop, len(ref_dirs))
    fronts = {}
    for seed in SEEDS[:args.seeds]:
        for share in SHARES:
            t0 = time.time()
            F, n_evals = run_variant(share, sets_, params_, ref_dirs, pop, args.gen, seed)
            fronts[share, seed] = (F, n_evals, time.time() - t0)
            print(f"seed {seed:5d} block_share {share:4.2f} front={len(F):3d} evals={n_evals} "
                  f"{time.time() - t0:6.1f}s", flush=True)

    allF = np.vstack([F for F, _, _ in fronts.values() if len(F)])
    ideal, nadir = allF.min(axis=0), allF.max(axis=0)
    scale = np.where(nadir - ideal > 1e-12, nadir - ideal, 1.0)
    hv = HV(ref_point=np.full(4, 1.1))
    rows = []
    for (share, seed), (F, n_evals, sec) in fronts.items():
        value = float(hv((F - ideal) / scale)) / 1.1 ** 4 if len(F) else 0.0
        rows.append({"block_share": share, "seed": seed, "hv": value, "front": len(F),
                     "n_evals": n_evals, "seconds": round(sec, 1)})

    out_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.instance))[0]
    path = os.path.join(out_dir, f"ablation_{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ref = {r["seed"]: r["hv"] for r in rows if r["block_share"] == 0.5}
    print(f"\n{'block_share':>11s} {'HV median':>10s} {'HV mean':>9s}  p (vs 0.5)")
    for share in SHARES:
        hv_v = {r["seed"]: r["hv"] for r in rows if r["block_share"] == share}
        seeds = sorted(set(ref) & set(hv_v))
        vals = np.array([hv_v[s] for s in seeds])
        p = "-"
        if share != 0.5 and len(seeds) >= 5 and np.any(vals != [ref[s] for s in seeds]):
            p = f"{wilcoxon([ref[s] for s in seeds], vals).pvalue:.4f}"
        print(f"{share:11.2f} {np.median(vals):10.4f} {vals.mean():9.4f}  {p}")
    print(f"\nwritten {os.path.relpath(path, BASE_DIR)}")


if __name__ == "__main__":
    main()
