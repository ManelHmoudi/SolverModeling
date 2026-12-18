"""QI-NSGA-III: NSGA-III with a quantum-inspired block crossover.

Everything is pymoo's NSGA-III (sampling, CV-based binary tournament, SBX,
polynomial mutation, duplicate elimination of the SBX offspring, reference-
direction survival, evaluation budget). Only the variation step differs:

  * each offspring slot is filled, with probability 1 - block_share, by the
    usual SBX + PM child, and with probability block_share by a quantum
    block crossover child followed by the same PM.

Quantum block crossover
  * The genes are partitioned into blocks (see "Blocks" below).
  * A Q-bit register holds one Q-bit per block, |q_k> = cos(theta_k)|0> +
    sin(theta_k)|1>, all starting at theta_k = pi/4 (equal superposition).
  * Child of two parents a, b drawn uniformly from the population: the
    register is measured; block k is copied whole from b if Q-bit k
    collapses to |1> (probability P_k = sin^2 theta_k), otherwise from a.
  * Rotation gate, after each NSGA-III survival: for every block, the
    survival rate r_b of the children that took it from b and r_a of those
    that took it from a give the target angle theta*_k = arcsin(sqrt(r_b /
    (r_a + r_b))); the Q-bit is rotated toward it,
        theta_k <- theta_k + delta * tanh((theta*_k - theta_k) / (pi/8)),
    and kept in [arcsin(sqrt(p_min)), arcsin(sqrt(1 - p_min))] so that no
    block is ever frozen (P_k in [p_min, 1 - p_min]).

Blocks:
  * IRP (irp_block_families): one block per client = its nT quantity genes
    and its priority gene (its whole delivery plan); one block per product
    class = its nT supplier-order genes;
  * any other problem (default): one block per variable.

The block crossover copies exact parent values: it creates no bias toward
the centre or the bounds of the search space. Evaluation budget, population
and survival are exactly NSGA-III's. With block_share = 0 the algorithm is
pymoo's NSGA-III, bit for bit (tests/test_qinsga3.py).
"""

import numpy as np
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.population import Population

BLOCK_SHARE = 0.5               # share of the offspring made by the block crossover
ROTATION_STEP = 0.01 * np.pi    # delta: largest rotation of a Q-bit per generation
P_MIN = 0.1                     # every P_k stays in [P_MIN, 1 - P_MIN]

NO_BLOCK_CHILD = -1             # "block_child" attribute of SBX children and parents


def irp_block_families(sets_):
    """Blocks of the IRP chromosome (solvers/nsga3/decoder.py layout), as
    families [(gene indices, block index of each gene, number of blocks)]:
    clients (quantity + priority genes of client l -> block l), then product
    classes (order genes of class p -> block p)."""
    from solvers.nsga3.decoder import PRODUCT_CLASSES
    nC, nT = len(sets_["clients"]), len(sets_["T"])
    n_qty, n_cls = nC * nT, len(PRODUCT_CLASSES)
    client_genes = np.r_[np.arange(n_qty), n_qty + np.arange(nC)]
    client_block = np.r_[np.arange(n_qty) // nT, np.arange(nC)]
    order_genes = n_qty + nC + np.arange(n_cls * nT)
    order_block = np.arange(n_cls * nT) // nT
    return [(client_genes, client_block, nC), (order_genes, order_block, n_cls)]


def variable_block_families(n_var):
    """Default blocks: one block per variable."""
    return [(np.arange(n_var), np.arange(n_var), n_var)]


class QubitRegister:
    """One Q-bit per block, stored as its angle theta (P(|1>) = sin^2 theta)."""

    def __init__(self, n_qubits, rotation_step=ROTATION_STEP, p_min=P_MIN):
        self.theta = np.full(n_qubits, np.pi / 4)
        self.rotation_step = rotation_step
        self.theta_min = np.arcsin(np.sqrt(p_min))
        self.theta_max = np.arcsin(np.sqrt(1.0 - p_min))

    @property
    def probabilities(self):
        return np.sin(self.theta) ** 2

    def measure(self, rng, n_children, family_sizes):
        """n_children independent measurements of the whole register, drawn
        family after family: a boolean (n_children, n_qubits) table."""
        P = self.probabilities
        start, outcomes = 0, []
        for size in family_sizes:
            outcomes.append(rng.random((n_children, size)) < P[start:start + size])
            start += size
        return np.hstack(outcomes)

    def rotate(self, target_p, active):
        """Rotation gate toward the angles whose P(|1>) is target_p, applied
        only to the Q-bits where active is True."""
        target = np.arcsin(np.sqrt(target_p))
        step = self.rotation_step * np.tanh((target - self.theta) / (np.pi / 8))
        self.theta = np.where(active, self.theta + step, self.theta)
        self.theta = np.clip(self.theta, self.theta_min, self.theta_max)


class QINSGA3(NSGA3):
    """pymoo NSGA-III with the quantum block crossover for block_share of the
    offspring.

    block_families: None (one block per variable) or the output of
    irp_block_families(sets_)."""

    def __init__(self, ref_dirs, block_families=None, block_share=BLOCK_SHARE,
                 rotation_step=ROTATION_STEP, p_min=P_MIN, **kwargs):
        super().__init__(ref_dirs, **kwargs)
        self.block_families = block_families
        self.block_share = block_share
        self.rotation_step = rotation_step
        self.p_min = p_min
        self.register = None        # QubitRegister, created at the first block crossover
        self._measured = None       # measurement table of the current generation

    # ── Variation ──────────────────────────────────────────────────────────────

    def _families(self, n_var):
        return self.block_families or variable_block_families(n_var)

    def _block_crossover(self, n, rng):
        """n children: parents a, b uniform; block k from b where Q-bit k
        was measured |1>, from a otherwise. Keeps the measurement table."""
        X = self.pop.get("X")
        families = self._families(X.shape[1])
        sizes = [n_blocks for _, _, n_blocks in families]
        if self.register is None:
            self.register = QubitRegister(sum(sizes), self.rotation_step, self.p_min)

        a = rng.integers(0, len(X), n)
        b = rng.integers(0, len(X), n)
        measured = self.register.measure(rng, n, sizes)

        from_b = np.zeros((n, X.shape[1]), dtype=bool)
        first_qubit = 0
        for genes, block, n_blocks in families:
            from_b[:, genes] = measured[:, first_qubit + block]
            first_qubit += n_blocks

        self._measured = measured
        return np.where(from_b, X[b], X[a])

    def _infill(self):
        rng = self.random_state
        off = self.mating.do(self.problem, self.pop, self.n_offsprings, algorithm=self, random_state=rng)
        if len(off) == 0:
            self.termination.force_termination = True
            return
        if self.block_share <= 0:
            return off

        use_block = rng.choice(2, len(off), p=[1.0 - self.block_share, self.block_share]) == 1
        X = off.get("X").copy()
        block_child = np.full(len(off), NO_BLOCK_CHILD)
        self._measured = None
        if use_block.any():
            n_block = int(use_block.sum())
            Y = self._block_crossover(n_block, rng)
            Y = self.mating.mutation._do(self.problem, Y, random_state=rng)
            X[use_block] = np.clip(Y, self.problem.xl, self.problem.xu)
            block_child[use_block] = np.arange(n_block)   # row in the measurement table

        off = Population.new(X=X)
        off.set("block_child", block_child)
        return off

    # ── Learning (rotation gate) ───────────────────────────────────────────────

    def _advance(self, infills=None, **kwargs):
        super()._advance(infills=infills, **kwargs)
        if infills is None or self._measured is None:
            return
        self._rotate_register(self._survivors())
        self.pop.set("block_child", np.full(len(self.pop), NO_BLOCK_CHILD))
        self._measured = None

    def _survivors(self):
        """Boolean per block child of this generation: did it survive?"""
        survived = np.zeros(len(self._measured), dtype=bool)
        rows = [r for r in self.pop.get("block_child") if r is not None and r != NO_BLOCK_CHILD]
        survived[rows] = True
        return survived

    def _rotate_register(self, survived):
        """Per block: survival rate of the children that took the block from b
        (r_b) and from a (r_a); rotate toward P = r_b / (r_a + r_b)."""
        from_b = self._measured
        s = survived.astype(float)[:, None]
        n_b, n_a = from_b.sum(axis=0), (~from_b).sum(axis=0)
        r_b = (from_b * s).sum(axis=0) / np.maximum(n_b, 1)
        r_a = ((~from_b) * s).sum(axis=0) / np.maximum(n_a, 1)
        total = r_a + r_b
        active = (total > 0) & (n_a > 0) & (n_b > 0)
        target_p = np.where(active, r_b / np.where(total > 0, total, 1.0), 0.5)
        self.register.rotate(target_p, active)
