"""Ablation of QI-NSGA-III's two mechanisms: the block crossover (share of the
offspring made by it, the rest by SBX) and the Q-bit register that learns the
parent of each block. block_share = 0 is pymoo's NSGA-III, 0.5 is QI-NSGA-III,
1 is block crossover alone. The extra variant "share_0.50_fixedP" keeps
block_share 0.5 but never rotates the Q-bits (rotation_step = 0, P stays 1/2):
it isolates the Q-bit learning from the block crossover.

Same evaluation budget (pop x gen), seeds, instance, population, mutation and
final-front rule for every variant (feasible non-dominated set of the last
population, no repair). Hypervolume on objectives normalised with the
ideal/nadir of the union of all final fronts of the instance, reference point
1.1, divided by 1.1^4. Wilcoxon signed-rank tests compare each variant with
share_0.50 (= QI-NSGA-III), paired by seed.

One JSON per run in results/ablation/<instance>/<variant>_seed<seed>.json,
written when the run ends: an interrupted ablation resumes where it stopped.

Usage:
    python -m scripts.run_ablation run --instance data/instance_100_clients.json --seeds 20 --workers 10
    python -m scripts.run_ablation analyse --instance data/instance_100_clients.json
        # results/ablation/<instance>/summary.csv: HV mean/std/median, Wilcoxon p
        # and wins against share_0.50, printed as a table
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

from solvers.nsga3.main import SEEDS, N_PARTITIONS                # noqa: E402

OUT_DIR = os.path.join(BASE_DIR, "results", "ablation")
REFERENCE = "share_0.50"                                          # = QI-NSGA-III
# variant label -> (block_share, rotation_step); None keeps QI-NSGA-III's default step
VARIANTS = {
    "share_0.00": (0.0, None),
    "share_0.25": (0.25, None),
    "share_0.50": (0.5, None),
    "share_0.75": (0.75, None),
    "share_1.00": (1.0, None),
    "share_0.50_fixedP": (0.5, 0.0),
}


def instance_tag(instance):
    return os.path.splitext(os.path.basename(instance))[0]


def run_path(tag, variant, seed):
    return os.path.join(OUT_DIR, tag, f"{variant}_seed{seed}.json")


# ── One run ───────────────────────────────────────────────────────────────────

def run_variant(variant, sets_, params_, ref_dirs, pop, n_gen, seed):
    """(final front F, n_evals, algorithm) of one variant on one seed."""
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    from solvers.nsga3.main import make_algorithm
    from solvers.nsga3.problem import IRPProblem
    share, rotation_step = VARIANTS[variant]
    algo = make_algorithm("qinsga3", sets_, pop, ref_dirs)
    algo.block_share = share
    if rotation_step is not None:
        algo.rotation_step = rotation_step      # read when the register is created
    res = minimize(IRPProblem(sets_, params_), algo, get_termination("n_eval", pop * n_gen),
                   seed=seed, verbose=False)
    F, G = res.pop.get("F"), res.pop.get("G")
    F = F[np.maximum(G, 0).sum(axis=1) <= 1e-9]
    if len(F):
        F = F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
    F = np.atleast_2d(F) if len(F) else np.empty((0, 4))
    return F, int(res.algorithm.evaluator.n_eval), res.algorithm


def run_one(job):
    instance, variant, seed, pop, n_gen = job
    from models.parameters import load_instance
    from pymoo.util.ref_dirs import get_reference_directions
    sets_, params_ = load_instance(instance)
    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=N_PARTITIONS)
    t0 = time.time()
    F, n_evals, _ = run_variant(variant, sets_, params_, ref_dirs, pop, n_gen, seed)
    share, rotation_step = VARIANTS[variant]
    out = {"variant": variant, "seed": seed, "block_share": share,
           "rotation_step": rotation_step, "n_evals": n_evals,
           "seconds": round(time.time() - t0, 1), "F": F.tolist()}
    tag = instance_tag(instance)
    path = run_path(tag, variant, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    os.replace(path + ".tmp", path)
    return f"{tag} {variant:18s} seed {seed:5d}: front {len(F):3d} evals={n_evals} {out['seconds']:8.1f}s"


def run(instance, n_seeds, n_gen, pop, workers):
    from multiprocessing import Pool
    from pymoo.util.ref_dirs import get_reference_directions
    pop = max(pop, len(get_reference_directions("das-dennis", 4, n_partitions=N_PARTITIONS)))
    tag = instance_tag(instance)
    jobs = [(instance, variant, seed, pop, n_gen) for seed in SEEDS[:n_seeds] for variant in VARIANTS
            if not os.path.exists(run_path(tag, variant, seed))]
    print(f"{len(jobs)} runs to do, {workers} in parallel", flush=True)
    with Pool(workers, maxtasksperchild=1) as pool:
        for line in pool.imap(run_one, jobs):
            print(time.strftime("%d/%m %H:%M "), line, flush=True)


# ── Analysis ──────────────────────────────────────────────────────────────────

def analyse(instance):
    from scipy.stats import wilcoxon
    from solvers.nsga3.metrics import normalised_hv
    tag = instance_tag(instance)
    runs = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            path = run_path(tag, variant, seed)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    runs[variant, seed] = json.load(fh)
    if not runs:
        sys.exit(f"no run found in {os.path.relpath(os.path.dirname(run_path(tag, REFERENCE, 0)), BASE_DIR)}")
    hv_of = normalised_hv({key: np.array(r["F"]) for key, r in runs.items()})
    ref = {s: hv_of[v, s] for v, s in hv_of if v == REFERENCE}

    rows = []
    for variant in VARIANTS:
        hv_v = {s: hv_of[v, s] for v, s in hv_of if v == variant}
        if not hv_v:
            continue
        vals = np.array(list(hv_v.values()))
        row = {"variant": variant, "runs": len(vals), "hv_mean": round(vals.mean(), 4),
               "hv_std": round(vals.std(ddof=1), 4) if len(vals) > 1 else 0.0,
               "hv_median": round(float(np.median(vals)), 4), "wilcoxon_p": "", "wins": ""}
        paired = sorted(set(ref) & set(hv_v))
        if variant != REFERENCE and paired:
            a, b = [ref[s] for s in paired], [hv_v[s] for s in paired]
            row["wins"] = sum(y > x for x, y in zip(a, b))
            if len(paired) >= 5 and any(x != y for x, y in zip(a, b)):
                row["wilcoxon_p"] = float(f"{wilcoxon(a, b).pvalue:.3g}")
        rows.append(row)

    path = os.path.join(OUT_DIR, tag, "summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'variant':18s} {'runs':>4s} {'HV mean':>9s} {'HV std':>8s} {'HV median':>10s} "
          f"{'p vs ' + REFERENCE:>16s} {'wins':>5s}")
    for r in rows:
        print(f"{r['variant']:18s} {r['runs']:4d} {r['hv_mean']:9.4f} {r['hv_std']:8.4f} "
              f"{r['hv_median']:10.4f} {r['wilcoxon_p']!s:>16s} {r['wins']!s:>5s}")
    print(f"written {os.path.relpath(path, BASE_DIR)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "analyse"))
    ap.add_argument("--instance", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--gen", type=int, default=300)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    if args.command == "run":
        run(args.instance, args.seeds, args.gen, args.pop, args.workers)
    else:
        analyse(args.instance)


if __name__ == "__main__":
    main()
