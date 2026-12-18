"""NSGA-III parent selection with every random draw taken from the run's seed.

pymoo 0.6.1.6 selects NSGA-III parents by binary tournament
(comp_by_cv_then_random): the smaller constraint violation wins, and a tie
is broken at random. When both parents are infeasible with the same CV, the
tie goes through pymoo's compare(), which is called without the
algorithm's random_state and therefore draws from a fresh, unseeded
generator: two runs with the same seed can then differ. Unconstrained
problems (DTLZ, MaF) never reach that branch; the IRP does.

cv_then_random is the same rule, with every tie broken by the algorithm's
seeded generator, so that a run is fully determined by its seed.
"""

import numpy as np
from pymoo.operators.selection.tournament import TournamentSelection


def cv_then_random(pop, P, random_state=None, **kwargs):
    """Winner of each pair (a, b) of P: the smaller CV if one of the two is
    infeasible and their CVs differ, otherwise a random one of the two."""
    winners = np.empty(len(P), dtype=int)
    for i, (a, b) in enumerate(P):
        cv_a, cv_b = float(pop[a].CV[0]), float(pop[b].CV[0])
        if (cv_a > 0.0 or cv_b > 0.0) and cv_a != cv_b:
            winners[i] = a if cv_a < cv_b else b
        else:
            winners[i] = random_state.choice([a, b])
    return winners[:, None]


def seeded_tournament():
    return TournamentSelection(func_comp=cv_then_random)
