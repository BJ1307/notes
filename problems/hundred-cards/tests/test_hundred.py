import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import hundred as C  # noqa: E402
import cpprun  # noqa: E402


def test_answer():
    assert C.D(27) == 95 and C.D(28) == 101 and C.best_c(100) == 28
    cd = C.construct(100)
    assert sum(cd.values()) == 100 and all(n >= 0 for n in cd.values())
    best, guesses, _ = C.guesser(cd)
    assert abs(best - 0.28) < 1e-12 and guesses == [2, 4, 7, 14, 28]
    for N in range(1, 25):                                  # 动态规划核对小 N
        assert C.brute_min_max(N) == C.best_c(N)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "hundred.cpp"))
    for N in (100, 37, 1000):
        out = subprocess.run([str(exe), str(N)], capture_output=True, text=True, check=True).stdout.split("\n")
        assert int(out[0].split()[1]) == C.best_c(N)
        got = {int(t.split(":")[0]): int(t.split(":")[1]) for t in out[1].split()[1:]}
        assert got == C.construct(N) and abs(float(out[2].split()[1]) - C.best_c(N) / N) < 1e-6


def test_five_values_followup():
    from fractions import Fraction as Fr
    counts, val = C.five_no_cost()
    assert counts == {1: 60, 2: 30, 3: 20, 4: 15, 5: 12} and val == Fr(60, 137)
    total, N, c, deck = C.five_with_cost()
    assert N == 8 and c == 4 and abs(total - 0.58) < 1e-12 and deck == {1: 4, 2: 2, 3: 1, 4: 1}
