"""QINSGA3 — Many-objective IRP solved with QI-NSGA-III (solvers/qinsga3/algorithm.py).

Usage (standalone):
    python -m solvers.qinsga3.main                          # instance_25_clients.json
    python -m solvers.qinsga3.main --instance 30
    python -m solvers.qinsga3.main --instance 25 --pop 200 --gen 200 --runs 3

Called from app.py via run_qinsga3_report(). Same settings, final front and
report as NSGA-III (solvers/nsga3/main.py::solve).
"""

import os
import sys

MODULE_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(MODULE_DIR))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from solvers.nsga3.main   import (POP_SIZE, N_GEN, CROSSOVER_PROB, MUTATION_PROB,
                                  solve, cli, render_from_instance as _render)
from solvers.nsga3.report import write_report

DEFAULT_REPORT_PATH = os.path.join(MODULE_DIR, "qinsga3_report.html")
_CHROM_CACHE_PATH   = os.path.join(MODULE_DIR, "qinsga3_chromosomes.json")


def run_qinsga3_solver(data_path=None, pop_size=POP_SIZE, n_gen=N_GEN,
                       crossover_prob=CROSSOVER_PROB, mutation_prob=MUTATION_PROB,
                       n_runs=1, repair_final_front: bool = True):
    return solve("qinsga3", data_path, pop_size, n_gen, crossover_prob, mutation_prob,
                 n_runs, repair_final_front, cache_path=_CHROM_CACHE_PATH)


def render_from_instance(data_path):
    """Re-evaluate cached QI-NSGA-III chromosomes with the current instance JSON."""
    return _render(data_path, cache_path=_CHROM_CACHE_PATH)


def run_qinsga3_report(output_path=DEFAULT_REPORT_PATH, data_path=None, n_runs=1, **kwargs):
    data = run_qinsga3_solver(data_path, n_runs=n_runs, **kwargs)
    return write_report(data, output_path, algo_label="QI-NSGA-III")


if __name__ == "__main__":
    cli("qinsga3", "qinsga3", MODULE_DIR, algo_label="QI-NSGA-III")
