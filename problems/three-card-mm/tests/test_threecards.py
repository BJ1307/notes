import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import threecards as T  # noqa: E402
import cpprun  # noqa: E402


def test_single_and_exploit():
    for real in (True, False):
        best, ms, _ = T.single_quote_best(real)
        assert best == F(-5, 2)
    assert T.exploit_mean(True) == F(33, 10) and T.exploit_mean(False) == F(12, 5)
    d = T.search_depths()
    assert max(d.values()) == 4 and F(sum(d.values()), 10) == F(17, 5)


def test_one_shot():
    real, m1 = T.one_shot_sequential(True)
    assert abs(float(real) + 5.36) < 1e-5 and abs(float(m1) - 16) < 1e-5
    integer, _ = T.one_shot_sequential(False)
    assert integer == F(-727, 125)


def test_sample_rounds():
    tot, log = T.play([3, 10, 6], 6, True, "learn")
    assert abs(float(tot) - 25) < 1e-4 and [float(m) for _, i, m, _, _ in log[:3]] == [16.5, 16.5, 16.5]
    tot, _ = T.play([2, 1, 1], 6, True, "hybrid")
    assert abs(float(tot) - 59) < 1e-4


def test_cpp():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "threecards.cpp")
    out = subprocess.run([str(exe), "8000", "3", "1"], capture_output=True, text=True, check=True).stdout.split("\n")
    rows = {(int(a), int(b), c): float(d) for a, b, c, d, _ in (l.split() for l in out if l)}
    assert abs(rows[(1, 1, "greedy")] + 5.36) < 0.15 and abs(rows[(1, 1, "learn")] + 7.5) < 0.4
