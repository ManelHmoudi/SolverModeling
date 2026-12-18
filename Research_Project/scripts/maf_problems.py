"""MaF1-MaF7 test problems (Cheng, Li, Tian, Zhang, Yang, Jin & Yao 2017, "A
benchmark test suite for evolutionary many-objective optimization", Complex &
Intelligent Systems 3(1), 67-81), translated from the PlatEMO reference
implementation. n_var = n_obj + k - 1, k = 10 (MaF1-6) or 20 (MaF7).
Used by scripts/run_benchmarks.py.
"""
import numpy as np
from pymoo.core.problem import Problem
from pymoo.util.ref_dirs import get_reference_directions

_MAF_K = {
    "MAF1": 10, "MAF2": 10, "MAF3": 10, "MAF4": 10, "MAF5": 10, "MAF6": 10,
    "MAF7": 20,
}


def _uniform_simplex_points(n_obj, n_partitions=12):
    """Points sur le simplexe unite (somme=1), i.e. PlatEMO's UniformPoint(N,M)."""
    return get_reference_directions("das-dennis", n_obj, n_partitions=n_partitions)


class MaF1(Problem):
    """DTLZ1 inverse -- front lineaire, oriente a l'oppose de l'origine."""

    def __init__(self, n_var, n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, x, out, *args, **kwargs):
        M = self.n_obj
        n = x.shape[0]
        X_, X_M = x[:, :M - 1], x[:, M - 1:]
        g = np.sum((X_M - 0.5) ** 2, axis=1)
        ones_col = np.ones((n, 1))
        cp = np.fliplr(np.cumprod(np.hstack([ones_col, X_]), axis=1))
        rev = np.hstack([ones_col, 1 - X_[:, ::-1]])
        factor = cp * rev
        out["F"] = (1 + g)[:, None] - (1 + g)[:, None] * factor

    def _calc_pareto_front(self, ref_dirs=None):
        if ref_dirs is None:
            ref_dirs = _uniform_simplex_points(self.n_obj)
        return 1 - ref_dirs


class MaF2(Problem):
    """DTLZ2BZ -- front spherique restreint a une bande angulaire etroite."""

    def __init__(self, n_var, n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0, vtype=float)

    def _group_slices(self):
        M, D = self.n_obj, self.n_var
        k = D - M + 1
        nk = k // M
        for m in range(M):
            if m < M - 1:
                yield slice(m * nk, (m + 1) * nk)
            else:
                yield slice((M - 1) * nk, k)

    def _evaluate(self, x, out, *args, **kwargs):
        M = self.n_obj
        n = x.shape[0]
        X_, X_M = x[:, :M - 1], x[:, M - 1:]
        g = np.zeros((n, M))
        for m, seg in enumerate(self._group_slices()):
            g[:, m] = np.sum((X_M[:, seg] / 2 + 0.25 - 0.5) ** 2, axis=1)
        theta = X_ / 2 + 0.25
        ones_col = np.ones((n, 1))
        cp = np.fliplr(np.cumprod(np.hstack([ones_col, np.cos(theta * np.pi / 2)]), axis=1))
        rev = np.hstack([ones_col, np.sin(theta[:, ::-1] * np.pi / 2)])
        out["F"] = (1 + g) * cp * rev

    @staticmethod
    def _reconstruct_c(R):
        """Reconstruit cos(theta) a partir des points du simplexe R
        (boucle recursive de PlatEMO MaF2.GetOptimum, traduction directe)."""
        n, M = R.shape
        c = np.zeros((n, M - 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            for j in range(2, M + 1):
                t = M - j
                prod_term = np.prod(c[:, t + 1:M - 1], axis=1)
                temp = R[:, j - 1] / R[:, 0] * prod_term
                c[:, t] = np.sqrt(1.0 / (1.0 + temp ** 2))
        return c

    _OVERSAMPLE_PARTITIONS = {3: 324, 4: 89}

    def _calc_pareto_front(self, ref_dirs=None):
        p = self._OVERSAMPLE_PARTITIONS.get(self.n_obj, 34)
        R = _uniform_simplex_points(self.n_obj, n_partitions=p)
        c = self._reconstruct_c(R)
        lo, hi = np.cos(3 * np.pi / 8), np.cos(np.pi / 8)
        valid = np.all((c >= lo) & (c <= hi), axis=1)
        c = c[valid]
        n = c.shape[0]
        ones_col = np.ones((n, 1))
        cp = np.fliplr(np.cumprod(np.hstack([ones_col, c]), axis=1))
        rev = np.hstack([ones_col, np.sqrt(1 - c[:, ::-1] ** 2)])
        return cp * rev


class MaF3(Problem):
    """DTLZ3 convexe -- fonction de distance multimodale, front convexe."""

    def __init__(self, n_var, n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, x, out, *args, **kwargs):
        M, D = self.n_obj, self.n_var
        n = x.shape[0]
        X_, X_M = x[:, :M - 1], x[:, M - 1:]
        k = D - M + 1
        g = 100 * (k + np.sum((X_M - 0.5) ** 2 - np.cos(20 * np.pi * (X_M - 0.5)), axis=1))
        ones_col = np.ones((n, 1))
        cp = np.fliplr(np.cumprod(np.hstack([ones_col, np.cos(X_ * np.pi / 2)]), axis=1))
        rev = np.hstack([ones_col, np.sin(X_[:, ::-1] * np.pi / 2)])
        f = (1 + g)[:, None] * cp * rev
        out["F"] = np.hstack([f[:, :M - 1] ** 4, f[:, M - 1:M] ** 2])

    def _calc_pareto_front(self, ref_dirs=None):
        if ref_dirs is None:
            ref_dirs = _uniform_simplex_points(self.n_obj)
        R = ref_dirs ** 2
        temp = np.sum(np.sqrt(R[:, :-1]), axis=1) + R[:, -1]
        R = R.copy()
        R[:, :-1] = R[:, :-1] / (temp ** 2)[:, None]
        R[:, -1] = R[:, -1] / temp
        return R


class MaF4(Problem):
    """DTLZ3 inverse et mise a l'echelle 2^1..2^M -- meme g multimodal que MaF3."""

    def __init__(self, n_var, n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, x, out, *args, **kwargs):
        M, D = self.n_obj, self.n_var
        n = x.shape[0]
        X_, X_M = x[:, :M - 1], x[:, M - 1:]
        k = D - M + 1
        g = 100 * (k + np.sum((X_M - 0.5) ** 2 - np.cos(20 * np.pi * (X_M - 0.5)), axis=1))
        ones_col = np.ones((n, 1))
        cp = np.fliplr(np.cumprod(np.hstack([ones_col, np.cos(X_ * np.pi / 2)]), axis=1))
        rev = np.hstack([ones_col, np.sin(X_[:, ::-1] * np.pi / 2)])
        f = (1 + g)[:, None] - (1 + g)[:, None] * cp * rev
        scale = 2.0 ** np.arange(1, M + 1)
        out["F"] = f * scale

    def _calc_pareto_front(self, ref_dirs=None):
        if ref_dirs is None:
            ref_dirs = _uniform_simplex_points(self.n_obj)
        R = ref_dirs / np.linalg.norm(ref_dirs, axis=1, keepdims=True)
        scale = 2.0 ** np.arange(1, self.n_obj + 1)
        return (1 - R) * scale


class MaF5(Problem):
    """DTLZ4 mise a l'echelle -- biais alpha=100 de DTLZ4, objectifs 2^M..2^1."""

    def __init__(self, n_var, n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, x, out, *args, **kwargs):
        M = self.n_obj
        n = x.shape[0]
        X_ = x[:, :M - 1] ** 100
        X_M = x[:, M - 1:]
        g = np.sum((X_M - 0.5) ** 2, axis=1)
        ones_col = np.ones((n, 1))
        cp = np.fliplr(np.cumprod(np.hstack([ones_col, np.cos(X_ * np.pi / 2)]), axis=1))
        rev = np.hstack([ones_col, np.sin(X_[:, ::-1] * np.pi / 2)])
        f = (1 + g)[:, None] * cp * rev
        scale = 2.0 ** np.arange(M, 0, -1)
        out["F"] = f * scale

    def _calc_pareto_front(self, ref_dirs=None):
        if ref_dirs is None:
            ref_dirs = _uniform_simplex_points(self.n_obj)
        R = ref_dirs / np.linalg.norm(ref_dirs, axis=1, keepdims=True)
        scale = 2.0 ** np.arange(self.n_obj, 0, -1)
        return R * scale


class MaF6(Problem):
    """DTLZ5(I=2,M) -- front degenere : une courbe a 1 parametre plongee en dimension M."""

    _I = 2  # PlatEMO fixe I=2 : exactement un angle libre quel que soit M

    def __init__(self, n_var, n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, x, out, *args, **kwargs):
        M, I = self.n_obj, self._I
        n = x.shape[0]
        X_, X_M = x[:, :M - 1].copy(), x[:, M - 1:]
        g = np.sum((X_M - 0.5) ** 2, axis=1)
        if M - 1 >= I:
            temp = g[:, None]
            X_[:, I - 1:M - 1] = (1 + 2 * temp * X_[:, I - 1:M - 1]) / (2 + 2 * temp)
        ones_col = np.ones((n, 1))
        cp = np.fliplr(np.cumprod(np.hstack([ones_col, np.cos(X_ * np.pi / 2)]), axis=1))
        rev = np.hstack([ones_col, np.sin(X_[:, ::-1] * np.pi / 2)])
        out["F"] = (1 + 100 * g)[:, None] * cp * rev

    def _calc_pareto_front(self, ref_dirs=None):
        M, I = self.n_obj, self._I
        R2 = get_reference_directions("das-dennis", I, n_partitions=10000)
        R2 = R2 / np.linalg.norm(R2, axis=1, keepdims=True)
        pad = np.repeat(R2[:, :1], M - I, axis=1)
        R = np.hstack([pad, R2])
        exponents = np.concatenate([[M - I], np.arange(M - I, 2 - I - 1, -1)])
        exponents = np.maximum(exponents, 0)
        return R / (np.sqrt(2.0) ** exponents)[None, :]


class MaF7(Problem):
    """DTLZ7 -- front de Pareto disconnecte (2^(M-1) regions separees)."""

    def __init__(self, n_var, n_obj):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, x, out, *args, **kwargs):
        M = self.n_obj
        n = x.shape[0]
        X_, X_M = x[:, :M - 1], x[:, M - 1:]
        g = 1 + 9 * np.mean(X_M, axis=1)
        f = np.empty((n, M))
        f[:, :M - 1] = X_
        f[:, M - 1] = (1 + g) * (M - np.sum(X_ / (1 + g)[:, None] * (1 + np.sin(3 * np.pi * X_)), axis=1))
        out["F"] = f

    _GRID_PTS = {2: 100, 3: 22}

    def _calc_pareto_front(self, ref_dirs=None):
        M = self.n_obj
        interval = np.array([0.0, 0.251412, 0.631627, 0.859401])
        median = (interval[1] - interval[0]) / (interval[3] - interval[2] + interval[1] - interval[0])
        pts = self._GRID_PTS.get(M - 1, max(2, round(10000 ** (1.0 / (M - 1)))))
        axes = [np.linspace(0.0, 1.0, pts) for _ in range(M - 1)]
        mesh = np.meshgrid(*axes, indexing="ij")
        X = np.stack([m.ravel() for m in mesh], axis=1)
        lo, hi = X <= median, X > median
        X = X.copy()
        X[lo] = X[lo] * (interval[1] - interval[0]) / median + interval[0]
        X[hi] = (X[hi] - median) * (interval[3] - interval[2]) / (1 - median) + interval[2]
        last = 2 * (M - np.sum(X / 2 * (1 + np.sin(3 * np.pi * X)), axis=1))
        return np.hstack([X, last[:, None]])


_MAF_CLASSES = {
    "MAF1": MaF1, "MAF2": MaF2, "MAF3": MaF3, "MAF4": MaF4,
    "MAF5": MaF5, "MAF6": MaF6, "MAF7": MaF7,
}

MAF_PROBLEM_NAMES = ["MaF1", "MaF2", "MaF3", "MaF4", "MaF5", "MaF6", "MaF7"]
MAF_DEGENERATE_PROBLEMS = set()  # MaF1-7 ont toutes un front analytique, quel que soit M


def get_maf_problem(name, n_obj):
    key = name.upper()
    return _MAF_CLASSES[key](n_var=n_obj + _MAF_K[key] - 1, n_obj=n_obj)
