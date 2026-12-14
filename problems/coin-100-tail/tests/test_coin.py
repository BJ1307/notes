"""第 39 题：精确值、递推、正态近似、上界、模拟；C++ 与 Python 一致。"""
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import coin as C  # noqa: E402


def test_exact_value_and_symmetry():
    p = C.exact()
    assert abs(float(p) - 0.0176001001088524) < 1e-15
    assert C.exact(100, 61) == C.exact(100, 0) - C.exact(100, 40)        # P(X ≥ 61) = P(X ≤ 39) = 1 − P(X ≥ 40)
    assert 2 * C.exact(100, 61) + C.exact(100, 40) - C.exact(100, 61) == 1


def test_approximations_and_bounds():
    e = float(C.exact())
    assert abs(C.normal() - e) < 5e-4 and abs(C.normal(cc=False) - e) > 3e-3
    assert e < C.chernoff() < 0.1 and e < C.hoeffding()
    for n in (10, 50, 200, 500):
        k = int(0.6 * n) + 1
        assert float(C.exact(n, k)) <= C.chernoff(n, k) + 1e-15


def test_simulation_close():
    assert abs(C.simulate(trials=400000) - float(C.exact())) < 4 * (0.0176 * 0.9824 / 400000) ** 0.5


def test_xorshift_bias_and_good_rng():
    import numpy as np
    exact = float(C.exact())
    S, T = 4000, 500
    x = np.random.default_rng(1).integers(1, 2**63, S, dtype=np.uint64)
    lut = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)
    pc = lambda a: sum(lut[(a >> np.uint64(16 * k)) & np.uint64(0xFFFF)] for k in range(4))
    def step(x):
        x ^= x << np.uint64(13); x ^= x >> np.uint64(7); x ^= x << np.uint64(17); return x
    hits = 0
    for _ in range(T):
        x = step(x); h = pc(x)
        x = step(x); h = h + pc(x & np.uint64((1 << 36) - 1))
        hits += int(np.sum(h >= 61))
    se = (exact * (1 - exact) / (S * T)) ** 0.5
    assert abs(hits / (S * T) - exact) / se > 4
    good = np.random.default_rng(2).binomial(100, 0.5, S * T)
    assert abs(np.mean(good >= 61) - exact) / se < 4

