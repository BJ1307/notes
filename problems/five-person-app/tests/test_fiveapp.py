import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import fiveapp as A  # noqa: E402
import cpprun  # noqa: E402


def test_trees_exact():
    cases = [(A.six(), 6, F(2)), (A.seven_grid(), 7, F(15, 7)), (A.seven_async(), 7, F(824, 399)),
             (A.seven_best(), 7, F(1768, 857)), (A.seventy(), 70, F(2))]
    for tree, n, e in cases:
        p, ev = A.evaluate(tree, n)
        assert set(p) == {F(1, n)} and ev == e
    assert max(A.max_k(t) for t, n, _ in cases if n == 7) == 5 and A.max_k(A.seventy()) == 59


def test_grid_and_primes():
    val, pol = A.grid_dp()
    assert val == F(15, 7) and pol[1] == 3 and pol[3] == 5
    assert A.bounded_impossible(7) and not A.bounded_impossible(6) and not A.bounded_impossible(60)
    assert A.prime_split() == [(59, {2: 1, 5: 1, 7: 1})]
    freq, mean = A.simulate(A.seven_async(), 7, trials=20000, seed=5)
    assert max(abs(x - 1 / 7) for x in freq) < 0.012 and abs(mean - 824 / 399) < 0.03


def test_lower_bound():
    lb, cases = A.lower_bound()
    assert lb == F(1029, 500)
    us = [u for u, _ in cases]
    assert us[:3] == [F(1, 25), F(1, 20), F(1, 15)]


def test_cpp():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "app.cpp")
    for mode, n, e, tol in (("grid", 7, 15 / 7, 0.02), ("async", 7, 824 / 399, 0.02), ("seventy", 70, 2.0, 0.08)):
        out = subprocess.run([str(exe), mode, "300000", "2"], capture_output=True, text=True, check=True).stdout.split()
        worst, mean = float(out[0]), float(out[1])
        assert worst < tol and abs(mean - e) < 0.01
