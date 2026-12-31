"""normalised_hv (solvers/nsga3/metrics.py): shared-scale hypervolume used by
the IRP campaign analysis."""
import os
import sys

import numpy as np
from pymoo.indicators.hv import HV

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from solvers.nsga3.metrics import normalised_distance_metrics, normalised_hv   # noqa: E402


def _reference_hv(fronts):
    """Straightforward formula: union ideal/nadir, scale 1 where the range is
    ~0, reference point 1.1, divided by 1.1**M."""
    union = np.vstack([F for F in fronts.values() if len(F)])
    ideal, nadir = union.min(axis=0), union.max(axis=0)
    scale = np.where(nadir - ideal <= 1e-12, 1.0, nadir - ideal)
    M = union.shape[1]
    return {k: float(HV(ref_point=np.full(M, 1.1))((F - ideal) / scale)) / 1.1 ** M if len(F) else 0.0
            for k, F in fronts.items()}


def test_matches_the_straightforward_formula_on_random_fronts():
    rng = np.random.default_rng(0)
    fronts = {("a", s): rng.random((rng.integers(5, 30), 4)) * [1, 10, 100, 1000] + [0, 5, -20, 300]
              for s in range(5)}
    got, ref = normalised_hv(fronts), _reference_hv(fronts)
    assert got.keys() == ref.keys()
    for k in ref:
        assert abs(got[k] - ref[k]) < 1e-12


def test_constant_objective_is_scaled_by_one():
    F = np.array([[1.0, 2.0, 5.0], [2.0, 1.0, 5.0]])
    got = normalised_hv({"x": F})
    assert abs(got["x"] - _reference_hv({"x": F})["x"]) < 1e-12


def test_empty_front_scores_zero():
    got = normalised_hv({"a": np.array([[0.0, 1.0], [1.0, 0.0]]), "b": np.empty((0, 2))})
    assert got["b"] == 0.0 and got["a"] > 0.0


def test_all_empty_input_does_not_crash():
    assert normalised_hv({"a": np.empty((0, 4)), "b": np.empty((0, 4))}) == {"a": 0.0, "b": 0.0}
    assert normalised_hv({}) == {}


def test_identical_fronts_have_zero_igd_and_gd():
    F = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    got = normalised_distance_metrics({"a": F, "b": F.copy()})
    for key in ("a", "b"):
        assert got[key]["IGD"] == 0.0 and got[key]["GD"] == 0.0


def test_dominated_front_has_larger_igd_and_gd():
    good = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    bad = good + 0.5
    got = normalised_distance_metrics({"good": good, "bad": bad})
    assert got["bad"]["IGD"] > got["good"]["IGD"] == 0.0
    assert got["bad"]["GD"] > got["good"]["GD"]


def test_spacing_is_zero_on_evenly_spaced_front_and_empty_front_is_nan():
    F = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    got = normalised_distance_metrics({"a": F, "empty": np.empty((0, 2))})
    assert abs(got["a"]["Spacing"]) < 1e-12
    assert all(np.isnan(v) for v in got["empty"].values())
    assert all(np.isnan(v) for r in normalised_distance_metrics({"e": np.empty((0, 2))}).values() for v in r.values())
    assert normalised_distance_metrics({}) == {}
