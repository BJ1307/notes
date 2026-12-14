"""第 56 题：公式、精确区间（对照 scipy）、模拟覆盖率。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import winrate as W  # noqa: E402


def test_formula():
    assert W.n_required(0.02) == 2401 and W.n_required(0.02, z=2) == 2500 and W.n_required(0.01) == 9604
    assert W.n_required(0.02, p=0.6) < 2401                         # p = 0.5 是最坏情况
    assert abs(W.wald_half(2401) - 0.02) < 1e-6


def test_exact_interval():
    from scipy.stats import beta
    for n, k in [(2401, 1200), (100, 37), (50, 0)]:
        lo, hi = W.clopper_pearson(k, n)
        elo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
        ehi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
        assert abs(lo - elo) < 1e-9 and abs(hi - ehi) < 1e-9
    assert W.n_exact() == 2449


def test_simulations():
    f, w = W.coverage_iid(0.5, 2401, 5000, 21)
    assert 0.93 < f < 0.97 and 0.93 < w < 0.97
    c, sd = W.coverage_markov(0.2, 2401, 500, 23)
    th, _, n_need = W.markov_theory(0.2, 2401)
    assert abs(c - th) < 0.05 and 3600 < n_need < 3603
    assert W.n_exact() == 2449
