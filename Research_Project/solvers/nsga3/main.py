"""
NSGA3 — Many-Objective IRP solved with NSGA-III (pymoo).

Usage (standalone):
    python -m solvers.nsga3.main                          # instance_25_clients.json
    python -m solvers.nsga3.main --instance 30
    python -m solvers.nsga3.main --instance 25 --pop 200 --gen 200 --runs 5

Called from app.py via run_nsga3_report(). solve() is shared with
QI-NSGA-III (solvers/qinsga3/main.py): same settings, same final front, same
report; only the algorithm object differs.
"""

import argparse
import json
import os
import sys
import time
import threading

import numpy as np

MODULE_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(MODULE_DIR))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from pymoo.algorithms.moo.nsga3    import NSGA3
from pymoo.util.ref_dirs           import get_reference_directions
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm   import PM
from pymoo.operators.sampling.rnd  import FloatRandomSampling
from pymoo.optimize                import minimize
from pymoo.termination             import get_termination

from models.parameters  import load_instance
from solvers.nsga3.decoder import n_genes
from .problem           import IRPProblem
from .report            import write_report, generate_and_open
from .report_builder    import _evaluate_pareto, _build_report_data
from .selection         import seeded_tournament

DEFAULT_REPORT_PATH = os.path.join(MODULE_DIR, "nsga3_report.html")
_CHROM_CACHE_PATH   = os.path.join(MODULE_DIR, "nsga3_chromosomes.json")

# Algorithm hyper-parameters (shared with QI-NSGA-III)
POP_SIZE       = 200
N_GEN          = 300  # budget = POP_SIZE * N_GEN evaluations
CROSSOVER_PROB = 0.9
# Polynomial mutation: per-gene rate 1/D (D = number of genes), Deb & Jain (2014);
# computed once the instance is loaded.
MUTATION_PROB  = None
N_PARTITIONS   = 8   # Das-Dennis: C(4+8-1,8) = 165 reference points for 4 objectives

# Distinct seeds for up to 30 consecutive runs (same list as the benchmarks)
SEEDS = [42, 137, 271, 491, 613, 733, 857, 977, 1009, 1123,
         1249, 1373, 1499, 1609, 1733, 1871, 1997, 2113, 2237, 2351,
         2467, 2593, 2711, 2837, 2953, 3079, 3191, 3313, 3433, 3557]

# One run at a time from the web app
_run_lock = threading.Lock()


def _final_front(pop):
    """Feasible, non-dominated members of a pymoo population (X array)."""
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    F, G, X = pop.get("F"), pop.get("G"), pop.get("X")
    feasible = np.maximum(G, 0).sum(axis=1) <= 1e-9 if G is not None and len(G) else np.ones(len(F), bool)
    if not feasible.any():
        return None
    idx = np.where(feasible)[0]
    front = NonDominatedSorting().do(F[idx], only_non_dominated_front=True)
    return X[idx[front]]


def make_algorithm(name, sets_, pop_size, ref_dirs, crossover_prob=CROSSOVER_PROB, mutation_prob=None):
    """NSGA-III ("nsga3") or QI-NSGA-III ("qinsga3") with the project's settings:
    random sampling, seeded CV tournament (selection.py), SBX(crossover_prob,
    eta 20), PM(per-gene rate mutation_prob, default 1/D, eta 20). prob=1.0
    in PM disables pymoo's per-individual gate: every individual may mutate,
    each gene with probability mutation_prob."""
    if mutation_prob is None:
        mutation_prob = 1.0 / n_genes(sets_)
    kw = dict(pop_size=pop_size, ref_dirs=ref_dirs, sampling=FloatRandomSampling(),
              selection=seeded_tournament(),
              crossover=SBX(prob=crossover_prob, eta=20),
              mutation=PM(prob=1.0, prob_var=mutation_prob, eta=20))
    if name == "nsga3":
        return NSGA3(**kw)
    from solvers.qinsga3.algorithm import QINSGA3, irp_block_families
    return QINSGA3(block_families=irp_block_families(sets_), **kw)


def render_from_instance(data_path, cache_path=_CHROM_CACHE_PATH):
    """Re-evaluate cached chromosomes with the current instance JSON."""
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            "No cached chromosomes. Run the algorithm at least once first."
        )
    with open(cache_path, encoding="utf-8") as f:
        cache = json.load(f)

    sets_, params_ = load_instance(data_path)
    n_genes_expected = n_genes(sets_)

    runs_data = []
    for i, run_cache in enumerate(cache["runs"]):
        pareto_X = np.array(run_cache["chromosomes"])
        if pareto_X.shape[1] != n_genes_expected:
            raise FileNotFoundError(  # stale cache: app.py re-runs
                f"Run {i+1}: cached chromosomes have {pareto_X.shape[1]} genes but the "
                f"current instance requires {n_genes_expected}. Re-run the algorithm."
            )
        repair = run_cache["meta_base"].get("repair_final_front", False)
        runs_data.append(_evaluate_pareto(pareto_X, sets_, params_, run_cache["meta_base"], repair=repair))

    return _build_report_data(runs_data)


def solve(algo="nsga3", data_path=None, pop_size=POP_SIZE, n_gen=N_GEN,
          crossover_prob=CROSSOVER_PROB, mutation_prob=MUTATION_PROB,
          n_runs=1, repair_final_front: bool = True, cache_path=_CHROM_CACHE_PATH):
    """Run NSGA-III or QI-NSGA-III n_runs times with distinct seeds, cache the
    Pareto fronts, return report data.

    Final front of a run: feasible non-dominated set of the last population
    (same rule for every algorithm). repair_final_front (default True):
    the front is decoded through the delivery-shift local search
    (solvers/qinsga3/repair.py) by _evaluate_pareto, for every algorithm.
    """
    tag = "NSGA3" if algo == "nsga3" else "QINSGA3"
    n_runs = max(1, min(20, int(n_runs)))

    if data_path is None:
        data_path = os.path.join(PROJECT_DIR, "data", "instance_25_clients.json")

    sets_, params_ = load_instance(data_path)
    n_clients      = len(sets_["clients"])
    D              = n_genes(sets_)
    if mutation_prob is None:
        mutation_prob = 1.0 / D

    problem  = IRPProblem(sets_, params_)
    ref_dirs = get_reference_directions("das-dennis", problem.n_obj, n_partitions=N_PARTITIONS)

    effective_pop = max(pop_size, len(ref_dirs))
    if effective_pop != pop_size:
        print(f"[{tag}] pop_size bumped {pop_size} → {effective_pop} "
              f"(must be >= n_ref_dirs={len(ref_dirs)})", flush=True)

    print(f"[{tag}] {n_clients} clients | {len(sets_['T'])} periods | "
          f"{len(sets_['M'])} vehicles | {D} genes | "
          f"pop={effective_pop} gen={n_gen} | runs={n_runs}", flush=True)

    if not _run_lock.acquire(blocking=False):
        raise RuntimeError(
            f"[{tag}] Another run is already in progress. "
            "Wait for it to finish before launching a new one."
        )

    raw_runs = []
    try:
        for run_idx in range(n_runs):
            seed = SEEDS[run_idx % len(SEEDS)]
            print(f"\n[{tag}] === Run {run_idx + 1}/{n_runs}  seed={seed} ===", flush=True)

            algorithm = make_algorithm(algo, sets_, effective_pop, ref_dirs, crossover_prob, mutation_prob)
            t_start = time.time()
            result  = minimize(
                problem,
                algorithm,
                # Budget in EVALUATIONS (pymoo counts the initial population),
                # identical for NSGA-III, QI-NSGA-III and MOEA/D.
                get_termination("n_eval", effective_pop * n_gen),
                verbose = True,
                seed    = seed,
            )
            elapsed = time.time() - t_start
            n_evals = int(result.algorithm.evaluator.n_eval)
            # pymoo's result.X keeps only the niche representatives; the
            # reported front is the whole feasible non-dominated set.
            pareto_X = _final_front(result.pop)

            if pareto_X is None or len(pareto_X) == 0:
                print(f"[{tag}] Run {run_idx + 1}: no feasible solutions — skipping.", flush=True)
                continue

            print(f"[{tag}] Run {run_idx + 1} done in {elapsed:.1f}s | "
                  f"Pareto front: {len(pareto_X)} solutions", flush=True)
            raw_runs.append({"seed": seed, "elapsed": elapsed, "pareto_X": pareto_X, "n_evals": n_evals})
    finally:
        _run_lock.release()

    if not raw_runs:
        raise RuntimeError(
            f"[{tag}] No feasible solutions found in any run (see the constraint vector "
            "in solvers/nsga3/problem.py: shift length, lateness, depot stock, closed cycle). "
            "Increase the budget or check the instance."
        )

    base_meta = {
        "instance":           f"{n_clients}_clients",
        "algorithm":          tag,
        "pop_size":           effective_pop,
        "n_gen":              n_gen,
        "crossover_prob":     crossover_prob,
        "mutation_prob":      mutation_prob,
        "n_runs":             n_runs,
        "n_completed":        len(raw_runs),
        "repair_final_front": repair_final_front,
    }

    runs_data = []
    for i, raw in enumerate(raw_runs):
        per_run_meta = {
            **base_meta,
            "run_id":    i + 1,
            "seed":      raw["seed"],
            "elapsed_s": round(raw["elapsed"], 1),
            "n_evals":   raw["n_evals"],
            "n_workers": 1,
        }
        runs_data.append(_evaluate_pareto(
            raw["pareto_X"], sets_, params_, per_run_meta, repair=repair_final_front,
        ))

    cache = {
        "n_runs": len(raw_runs),
        "runs": [
            {
                "seed":        raw["seed"],
                "chromosomes": raw["pareto_X"].tolist(),
                "meta_base":   runs_data[i]["meta"],
            }
            for i, raw in enumerate(raw_runs)
        ],
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    return _build_report_data(runs_data)


def run_nsga3(data_path=None, pop_size=POP_SIZE, n_gen=N_GEN,
              crossover_prob=CROSSOVER_PROB, mutation_prob=MUTATION_PROB,
              n_runs=1, repair_final_front: bool = True):
    return solve("nsga3", data_path, pop_size, n_gen, crossover_prob, mutation_prob,
                 n_runs, repair_final_front)


def run_nsga3_report(output_path=DEFAULT_REPORT_PATH, data_path=None,
                     pop_size=POP_SIZE, n_gen=N_GEN,
                     crossover_prob=CROSSOVER_PROB, mutation_prob=MUTATION_PROB,
                     n_runs=1, repair_final_front: bool = True):
    data = run_nsga3(data_path, pop_size, n_gen, crossover_prob, mutation_prob, n_runs,
                     repair_final_front=repair_final_front)
    return write_report(data, output_path)


def cli(algo, report_prefix, module_dir, algo_label=None):
    """Command line shared by solvers/nsga3/main.py and solvers/qinsga3/main.py."""
    from scripts.generate_synthetic_instances import SIZES
    parser = argparse.ArgumentParser(description=f"{algo_label or 'NSGA-III'} solver for the many-objective IRP")
    parser.add_argument("--instance", default="25", choices=[str(n) for n in sorted(SIZES)])
    parser.add_argument("--pop",  type=int,   default=POP_SIZE)
    parser.add_argument("--gen",  type=int,   default=N_GEN)
    parser.add_argument("--cx",   type=float, default=CROSSOVER_PROB)
    parser.add_argument("--mut",  type=float, default=None,
                        help="Per-gene mutation probability (default: 1/D, D=number of genes)")
    parser.add_argument("--runs", type=int,   default=1)
    args = parser.parse_args()

    dp   = os.path.join(PROJECT_DIR, "data", f"instance_{args.instance}_clients.json")
    out  = os.path.join(module_dir, f"{report_prefix}_report_{args.instance}clients.html")
    cache = os.path.join(module_dir, f"{report_prefix}_chromosomes.json")
    data = solve(algo, dp, args.pop, args.gen, args.cx, args.mut, args.runs, cache_path=cache)
    path = write_report(data, out, **({"algo_label": algo_label} if algo_label else {}))
    print(f"Report → {path}", flush=True)
    generate_and_open(path)


if __name__ == "__main__":
    cli("nsga3", "nsga3", MODULE_DIR)
