"""第 39 题：精确值、递推、正态近似、上界、模拟；C++ 与 Python 一致。"""
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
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


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "coin.cpp")
    out = cpprun.run(exe, "100 61 400000\n")
    vals = {ln.split()[0]: float(ln.split()[1]) for ln in out.strip().splitlines()}
    e = float(C.exact())
    assert abs(vals["exact"] - e) < 1e-12 and abs(vals["recursion"] - e) < 1e-12
    assert abs(vals["normal_cc"] - C.normal()) < 1e-12
    assert abs(vals["simulation"] - e) < 4 * (e * (1 - e) / 400000) ** 0.5
    out2 = cpprun.run(exe, "126 70 1000\n")
    assert abs(float(out2.split()[1]) - sum(comb(126, k) for k in range(70, 127)) / 2 ** 126) < 1e-12
