import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import sorting as S  # noqa: E402
import cpprun  # noqa: E402


def test_exact_and_numeric():
    P, cuts = S.exact_probs(6)
    assert P[2] == F(3, 4) and P[3] == F(377, 726) == S.exact_p3()
    assert cuts[3][1] == F(3, 11) and cuts[4][2] == F(1, 2)
    Pn, _ = S.win_probs(8, grid=100001)
    assert all(abs(float(P[n]) - Pn[n]) < 1e-8 for n in range(2, 7))
    ev = [n * n * Pn[n] for n in range(1, 9)]
    assert max(range(1, 9), key=lambda n: ev[n - 1]) == 5 and 5.5 < max(ev) < 5.6


def test_cpp_and_simulation():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "sorting.cpp")
    out = subprocess.run([str(exe), "6", "100001"], capture_output=True, text=True, check=True).stdout.split("\n")
    P, _ = S.exact_probs(6)
    for line in out:
        if line.strip():
            n, p, _ = line.split()
            assert abs(float(p) - float(P[int(n)])) < 1e-8
    Pf = [float(x) for x in P]
    assert abs(S.simulate(4, Pf, games=20000, seed=3) - Pf[4]) < 0.015


def test_n5_positions():
    P, _ = S.exact_probs(5)
    Pf = [float(x) for x in P]
    assert abs(S.value([(0, 0.1), (3, 0.8), (0, 0.1)], Pf) - 0.8 ** 3 * 377 / 726) < 1e-12
    vals = [S.value([(k - 1, 0.5), (5 - k, 0.5)], Pf) for k in range(1, 6)]
    assert max(vals) == vals[2] == 27 / 128


def test_walkthrough():
    PEX, _ = S.exact_probs(6)
    P = [float(p) for p in PEX]
    rows = S.walkthrough(5, [0.197, 0.769, 0.733], P)
    assert [r[2] for r in rows] == [2, 4, 3]
    assert abs(rows[1][3] - 6 * 0.197 * 0.572 * 0.231) < 1e-9
    assert abs(rows[2][3] - 2 * 0.197 * 0.231) < 1e-9 and len(rows[2][1]) == 1
    assert abs(dict(rows[1][1])[5] - 3 * 0.197 * 0.572 ** 2 * 0.75) < 1e-9
