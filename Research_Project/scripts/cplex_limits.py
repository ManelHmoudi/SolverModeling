"""Size limits of the exact CPLEX model.

For each instance and each objective, minimise that objective alone with a
time limit and record the status, the exact objective value, the best bound,
the relative MIP gap and the solve time. Rows are appended to the CSV as soon
as a solve ends, and each solve writes its CPLEX log (gap progress) next to
the CSV, so a long run can be followed and interrupted.

With --until-fail, sizes are solved in increasing order and an objective
that is not proven optimal at one size is skipped for every larger size: the
run maps, objective by objective, the largest instance CPLEX solves exactly.

Usage:
    python -m scripts.cplex_limits                       # 3 5 8 10 15 clients, 600 s
    python -m scripts.cplex_limits --all --until-fail --timelimit 0 --out limits.csv
        # every instance of the main series, no time limit, until CPLEX fails
    python -m scripts.cplex_limits 15 40 --timelimit 300
    python -m scripts.cplex_limits 8 --timelimit 0 --objectives f1,f3 --out limits_no_timelimit.csv
        # --timelimit 0: no time limit; the run then stops only at optimality or
        # when the search tree exceeds TREE_MEMORY_MB (node files compressed on disk)
"""

import csv
import os
import sys
import time

from docplex.mp.model import Model

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from models.constraints import add_all_constraints                       # noqa: E402
from models.objectives import build_all_objectives, exact_objective_values  # noqa: E402
from models.parameters import load_instance                              # noqa: E402
from models.variables import build_variables                             # noqa: E402

DEFAULT_SIZES = (3, 5, 8, 10, 15)
OUT_DIR = os.path.join(BASE_DIR, "benchmarks", "cplex")
WORK_MEM_MB = 4096        # in-RAM working memory; beyond it, nodes go to disk
TREE_MEMORY_MB = 15000    # largest search tree (compressed node files on disk)
FIELDS = ("clients", "periods", "vehicles", "n_vars", "n_constraints", "objective", "status",
          "value", "best_bound", "gap_pct", "time_s", "timelimit_s")


def is_optimal(row):
    return row["status"].startswith("integer optimal")


def solve_instance(n, timelimit, objectives, log_dir):
    sets_, params_ = load_instance(os.path.join(BASE_DIR, "data", f"instance_{n}_clients.json"))
    for obj in objectives:
        mdl = Model(name=f"IRP_{n}_{obj}")
        if timelimit > 0:
            mdl.parameters.timelimit = timelimit
        mdl.parameters.workmem = WORK_MEM_MB
        mdl.parameters.mip.strategy.file = 3               # node files on disk, compressed
        mdl.parameters.workdir = log_dir
        mdl.parameters.mip.limits.treememory = TREE_MEMORY_MB
        vars_ = build_variables(mdl, sets_, params_)
        exprs = build_all_objectives(mdl, vars_, sets_, params_)
        add_all_constraints(mdl, vars_, sets_, params_)
        mdl.minimize(exprs[obj])
        start = time.perf_counter()
        with open(os.path.join(log_dir, f"{n}_clients_{obj}.log"), "w", encoding="utf-8") as log:
            sol = mdl.solve(log_output=log)
        elapsed = time.perf_counter() - start
        det = mdl.solve_details
        row = {"clients": n, "periods": len(sets_["T"]), "vehicles": len(sets_["M"]),
               "n_vars": mdl.number_of_variables, "n_constraints": mdl.number_of_constraints,
               "objective": obj, "status": det.status, "time_s": round(elapsed, 1),
               "timelimit_s": timelimit or "none", "value": "", "best_bound": "", "gap_pct": ""}
        if sol:
            row["value"] = round(exact_objective_values(vars_, exprs, sets_, params_)[obj], 4)
            row["best_bound"] = round(det.best_bound, 4)
            row["gap_pct"] = round(100 * det.mip_relative_gap, 2)
        print(f"{n:3d} clients {obj}: {row['status']:<35} value={row['value']!s:<12} "
              f"gap={row['gap_pct']!s:>6}%  {row['time_s']:>7.1f}s", flush=True)
        mdl.end()
        yield row


def main(argv):
    timelimit = 600
    if "--timelimit" in argv:
        i = argv.index("--timelimit")
        timelimit = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    objectives, out_name = ("f1", "f2", "f3", "f4"), "limits.csv"
    if "--objectives" in argv:
        i = argv.index("--objectives")
        objectives = tuple(argv[i + 1].split(","))
        argv = argv[:i] + argv[i + 2:]
    if "--out" in argv:
        i = argv.index("--out")
        out_name = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    until_fail = "--until-fail" in argv
    if "--all" in argv:
        from scripts.generate_synthetic_instances import SIZES
        sizes = sorted(SIZES)
    else:
        sizes = sorted(int(a) for a in argv if a.isdigit()) or DEFAULT_SIZES
    out = os.path.join(OUT_DIR, out_name)
    log_dir = os.path.join(OUT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    new_file = not os.path.exists(out)
    with open(out, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for n in sizes:
            if not objectives:
                print("every objective has failed: stop", flush=True)
                break
            for row in solve_instance(n, timelimit, objectives, log_dir):
                writer.writerow(row)
                fh.flush()
                if until_fail and not is_optimal(row):
                    objectives = tuple(o for o in objectives if o != row["objective"])


if __name__ == "__main__":
    main(sys.argv[1:])
