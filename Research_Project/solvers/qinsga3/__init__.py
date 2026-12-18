"""QI-NSGA-III — NSGA-III with SBX + quantum block crossover for the many-objective IRP."""

from .algorithm import QINSGA3, QubitRegister, irp_block_families, BLOCK_SHARE
from .main      import run_qinsga3_solver, run_qinsga3_report, render_from_instance

__all__ = [
    "QINSGA3",
    "QubitRegister",
    "irp_block_families",
    "BLOCK_SHARE",
    "run_qinsga3_solver",
    "run_qinsga3_report",
    "render_from_instance",
]
