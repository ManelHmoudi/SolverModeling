"""QI-NSGA-III (solvers/qinsga3/algorithm.py): it differs from pymoo's
NSGA-III only by the quantum block crossover, the block crossover and the
Q-bit register do what their docstrings say, and every IRP run is fully
determined by its seed (solvers/nsga3/selection.py)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pymoo.algorithms.moo.nsga3 import NSGA3                      # noqa: E402
from pymoo.operators.crossover.sbx import SBX                     # noqa: E402
from pymoo.operators.mutation.pm import PM                        # noqa: E402
from pymoo.operators.sampling.rnd import FloatRandomSampling      # noqa: E402
from pymoo.optimize import minimize                               # noqa: E402
from pymoo.problems import get_problem                            # noqa: E402
from pymoo.util.ref_dirs import get_reference_directions          # noqa: E402

from models.parameters import load_instance                       # noqa: E402
from solvers.nsga3.decoder import n_genes                         # noqa: E402
from solvers.nsga3.main import make_algorithm                     # noqa: E402
from solvers.nsga3.problem import IRPProblem                      # noqa: E402
from solvers.nsga3.selection import cv_then_random                 # noqa: E402
from solvers.qinsga3.algorithm import (QINSGA3, QubitRegister, P_MIN,  # noqa: E402
                                      irp_block_families)

DTLZ2 = get_problem("dtlz2", n_var=12, n_obj=3)
RD3 = get_reference_directions("das-dennis", 3, n_partitions=12)
RD4 = get_reference_directions("das-dennis", 4, n_partitions=8)


def _dtlz(cls, **kw):
    return cls(pop_size=92, ref_dirs=RD3, sampling=FloatRandomSampling(), crossover=SBX(prob=1.0, eta=20),
               mutation=PM(prob=1.0, prob_var=1 / 12, eta=20), **kw)


@pytest.fixture(scope="module")
def irp5():
    sets_, params_ = load_instance(os.path.join(ROOT, "data", "instance_5_clients.json"))
    return sets_, params_


def test_share_zero_is_nsga3_dtlz():
    a = minimize(DTLZ2, _dtlz(NSGA3), ("n_eval", 3000), seed=7).pop.get("F")
    b = minimize(DTLZ2, _dtlz(QINSGA3, block_share=0.0), ("n_eval", 3000), seed=7).pop.get("F")
    assert np.array_equal(a, b)


def test_share_zero_is_nsga3_irp(irp5):
    sets_, params_ = irp5
    a = minimize(IRPProblem(sets_, params_), make_algorithm("nsga3", sets_, 200, RD4),
                 ("n_eval", 2000), seed=3).pop.get("F")
    q = make_algorithm("qinsga3", sets_, 200, RD4)
    q.block_share = 0.0
    b = minimize(IRPProblem(sets_, params_), q, ("n_eval", 2000), seed=3).pop.get("F")
    assert np.array_equal(a, b)


def test_same_budget_as_nsga3():
    a = minimize(DTLZ2, _dtlz(NSGA3), ("n_eval", 3000), seed=5).algorithm.evaluator.n_eval
    b = minimize(DTLZ2, _dtlz(QINSGA3), ("n_eval", 3000), seed=5).algorithm.evaluator.n_eval
    assert a == b


def test_irp_blocks_cover_every_gene_once(irp5):
    sets_, _ = irp5
    genes = np.concatenate([g for g, _, _ in irp_block_families(sets_)])
    assert np.array_equal(np.sort(genes), np.arange(n_genes(sets_)))


def test_irp_block_crossover_copies_whole_blocks(irp5):
    sets_, params_ = irp5
    alg = make_algorithm("qinsga3", sets_, 200, RD4)
    alg.setup(IRPProblem(sets_, params_), termination=("n_eval", 1000), seed=1)
    alg.next()
    X = alg.pop.get("X")
    Y = alg._block_crossover(300, np.random.default_rng(4))
    for genes, block, n_blocks in irp_block_families(sets_):
        for k in range(n_blocks):
            idx = genes[block == k]
            # the block of each child equals the same block of one population member
            assert all((X[:, idx] == y[idx]).all(axis=1).any() for y in Y)


def test_uniform_blocks_by_default_and_no_bound_pile_up():
    alg = _dtlz(QINSGA3)
    alg.setup(DTLZ2, termination=("n_eval", 1000), seed=1)
    alg.next()
    X = alg.pop.get("X")
    Y = alg._block_crossover(2000, np.random.default_rng(0))
    assert all(np.isin(Y[:, j], X[:, j]).all() for j in range(X.shape[1]))
    off = alg._infill().get("X")
    assert (off >= DTLZ2.xl).all() and (off <= DTLZ2.xu).all()
    assert ((off == DTLZ2.xl) | (off == DTLZ2.xu)).mean() < 0.01


# ── Q-bit register ────────────────────────────────────────────────────────────

def test_register_starts_in_equal_superposition():
    reg = QubitRegister(7)
    assert np.allclose(reg.probabilities, 0.5)


def test_register_measurement_follows_probabilities():
    reg = QubitRegister(3)
    reg.theta = np.arcsin(np.sqrt([0.2, 0.5, 0.8]))
    outcomes = reg.measure(np.random.default_rng(0), 20000, [2, 1])
    assert outcomes.shape == (20000, 3)
    assert np.allclose(outcomes.mean(axis=0), [0.2, 0.5, 0.8], atol=0.01)


def test_rotation_moves_toward_target_and_respects_bounds():
    reg = QubitRegister(3)
    before = reg.probabilities.copy()
    reg.rotate(np.array([1.0, 0.0, 0.9]), active=np.array([True, True, False]))
    after = reg.probabilities
    assert after[0] > before[0] and after[1] < before[1] and after[2] == before[2]
    for _ in range(2000):
        reg.rotate(np.array([1.0, 0.0, 1.0]), active=np.ones(3, bool))
    assert np.allclose(reg.probabilities, [1 - P_MIN, P_MIN, 1 - P_MIN])


def test_register_learns_during_a_run(irp5):
    sets_, params_ = irp5
    res = minimize(IRPProblem(sets_, params_), make_algorithm("qinsga3", sets_, 200, RD4),
                   ("n_eval", 3000), seed=2)
    P = res.algorithm.register.probabilities
    assert len(P) == len(sets_["clients"]) + 2        # one Q-bit per client and per product class
    assert not np.allclose(P, 0.5)
    assert ((P >= P_MIN - 1e-12) & (P <= 1 - P_MIN + 1e-12)).all()


# ── Reproducibility ───────────────────────────────────────────────────────────

class _Ind:
    def __init__(self, cv):
        self.CV = np.array([cv])


def test_tournament_prefers_smaller_cv_and_breaks_ties_with_the_seed():
    pop = [_Ind(0.0), _Ind(2.0), _Ind(2.0), _Ind(5.0), _Ind(0.0)]
    P = np.array([[0, 1], [3, 1], [1, 2], [0, 4]] * 50)
    w1 = cv_then_random(pop, P, random_state=np.random.default_rng(9))[:, 0]
    w2 = cv_then_random(pop, P, random_state=np.random.default_rng(9))[:, 0]
    assert (w1[0::4] == 0).all() and (w1[1::4] == 1).all()      # smaller CV wins
    assert set(w1[2::4]) == {1, 2} and set(w1[3::4]) == {0, 4}   # ties: either one
    assert np.array_equal(w1, w2)                                # ... decided by the seed


@pytest.mark.parametrize("algo", ["nsga3", "qinsga3"])
def test_irp_run_is_determined_by_its_seed(algo):
    sets_, params_ = load_instance(os.path.join(ROOT, "data", "instance_40_clients.json"))
    X = [minimize(IRPProblem(sets_, params_), make_algorithm(algo, sets_, 200, RD4),
                  ("n_eval", 2000), seed=137).pop.get("X") for _ in range(2)]
    assert np.array_equal(X[0], X[1])
