"""第 29 题：2/3；离散精确值；两种公式一致；模拟（加权平均和真的随机抽乘客）；Beta 推广；飞机大小；C++ 与 Python 一致。"""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import occupancy as O  # noqa: E402


def test_exact_answers():
    assert O.uniform_answer() == Fraction(2, 3)
    assert O.size_biased_mean(Fraction(1, 2), Fraction(1, 3)) == O.via_variance(Fraction(1, 2), Fraction(1, 12)) == Fraction(2, 3)
    for C in [1, 2, 10, 100]:
        assert O.discrete_answer(C) == Fraction(2 * C + 1, 3 * C)
    assert O.beta_answer(1, 1) == Fraction(2, 3)


def test_simulation_and_sampling():
    fa, pa, occ, k = O.simulate(200000, 100, seed=2)
    assert abs(fa - 0.5) < 0.003 and abs(pa - float(O.discrete_answer(100))) < 0.003
    s = O.sample_passengers(occ, k, 200000, seed=3)
    assert abs(s.mean() - float(O.discrete_answer(100))) < 0.004
    assert abs(np.mean(s > 0.5) - 0.75) < 0.006                # P(乘客的航班超过一半满) ≈ 3/4


def test_beta_family_by_simulation():
    rng = np.random.default_rng(4)
    for a, b in [(2, 5), (0.5, 0.5), (3, 1)]:
        x = rng.beta(a, b, 2000000)
        assert abs((x * x).sum() / x.sum() - float(O.beta_answer(a, b))) < 0.002


def test_independent_capacity_does_not_matter():
    rng = np.random.default_rng(5)
    occ = rng.random(400000); cap = rng.choice([50, 180, 400], 400000)
    assert abs(O.with_capacity(cap, occ) - 2 / 3) < 0.003


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "occupancy.cpp")
    out = cpprun.run(exe, "exact 100\nexact 7\nsim 200000 100 9\n").strip().splitlines()
    for line, C in zip(out[:2], [100, 7]):
        a, b = map(float, line.split())
        assert np.isclose(a, float(O.discrete_answer(C))) and np.isclose(b, float(O.discrete_answer(C)))
    fa, pa, sp = map(float, out[2].split())
    assert abs(fa - 0.5) < 0.003 and abs(pa - 0.67) < 0.003 and abs(sp - 0.67) < 0.005
