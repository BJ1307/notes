"""第 28 题：前缀最小值 = 真实运动的极限；精确分布 = 穷举；期望 H_n、方差；和速度分布无关；车队算法。"""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cars as C  # noqa: E402
import cpprun  # noqa: E402


def simulate_events(x0, v, t_end):
    """独立的验证：逐个事件模拟（下一次追尾发生在什么时候），不用位置公式。"""
    x, s, t = list(map(float, x0)), list(map(float, v)), 0.0
    while True:
        best = None
        for i in range(1, len(x)):
            gap, dv = x[i - 1] - x[i], s[i] - s[i - 1]
            if gap > 1e-12 and dv > 0:
                tc = gap / dv
                if best is None or tc < best[0]:
                    best = (tc, i)
        if best is None or t + best[0] > t_end:
            dt = t_end - t
            return [xi + si * dt for xi, si in zip(x, s)]
        dt, i = best
        x = [xi + si * dt for xi, si in zip(x, s)]; t += dt
        x[i] = x[i - 1]
        for j in range(i, len(x)):                         # 追上的车以及紧跟在它后面已经连着的车，一起降到前车的速度
            if j == i or abs(x[j] - x[j - 1]) < 1e-12:
                s[j] = min(s[j], s[j - 1])
            else:
                break


def test_position_formula_matches_event_simulation():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.integers(2, 9)
        x0 = np.sort(rng.random(n) * 10)[::-1]; v = rng.random(n)
        t = rng.random() * 30
        assert np.allclose(C.positions_at(x0, v, t), simulate_events(x0, v, t), atol=1e-8)


def test_long_run_equals_prefix_minima():
    rng = np.random.default_rng(2)
    for _ in range(200):
        n = rng.integers(1, 12)
        x0 = np.sort(rng.random(n) * 10)[::-1]; v = rng.random(n) + 0.01
        assert C.groups_at(x0, v, 1e7, tol=1e-6) == C.count_groups(v)


def test_exact_distribution_matches_enumeration():
    for n in range(1, 8):
        d = C.distribution(n)
        assert d == C.brute_distribution(n)
        assert sum(m * p for m, p in enumerate(d)) == C.harmonic(n, exact=True)
        mean = C.harmonic(n, exact=True)
        assert np.isclose(float(sum((m - mean) ** 2 * p for m, p in enumerate(d))), C.variance(n))


def test_monte_carlo_any_distribution():
    for dist in ["uniform", "exponential", "lognormal"]:
        m, v = C.monte_carlo(20, 200000, seed=3, dist=dist)
        assert abs(m - C.harmonic(20)) < 0.02 and abs(v - C.variance(20)) < 0.05


def test_car_fleet_examples():
    assert C.car_fleet(12, [10, 8, 0, 5, 3], [2, 4, 1, 1, 3]) == 3
    assert C.car_fleet(10, [3], [3]) == 1
    assert C.car_fleet(100, [0, 2, 4], [4, 2, 1]) == 1


def test_extensions_and_exam():
    import extensions as X
    import car_fleet_exam as F
    rng = np.random.default_rng(2)
    for t in (0.5, 2.0, 5.0, 50.0):
        sim = np.mean([C.groups_at(np.array([1.0, 0.0]), rng.uniform(0.5, 1.5, 2), t) for _ in range(40000)])
        assert abs(sim - X.two_cars_expected_groups(t)) < 0.01
    assert abs(X.records_sim(250, 20000) - X.records_random_walk_mean(250)) < 0.2
    assert abs(X.records_sim(250, 20000, walk=False) - C.harmonic(251)) < 0.1
    assert F.car_fleet(12, [10, 8, 0, 5, 3], [2, 4, 1, 1, 3]) == 3
    exe = cpprun.compile_cpp(HERE.parent / "code" / "car_fleet_exam.cpp")
    for _ in range(200):
        n = int(rng.integers(1, 12)); target = 100
        pos = list(rng.choice(100, n, replace=False)); spd = list(rng.integers(1, 10, n))
        out = int(cpprun.run(exe, f"{target} {n}\n{' '.join(map(str, pos))}\n{' '.join(map(str, spd))}\n"))
        assert out == F.car_fleet(target, pos, spd) == C.car_fleet(target, pos, spd)
