import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import reroll as R  # noqa: E402
import cpprun  # noqa: E402


def test_die():
    assert R.ev(4) == F(17, 4)                                   # 1 到 3 重掷：期望 4.25
    assert R.outcome(4, 5) == (F(29, 72), F(7, 36)) and R.score(4, 5) == F(1, 2)
    assert R.symmetric_equilibria() == [4, 5]
    assert R.value_keep(4, 4) == R.value_reroll(4) == F(3, 8)     # 手里是 4 时留不留一样


def test_continuous():
    assert abs(R.best_threshold_cont(R.GOLDEN) - R.GOLDEN) < 1e-12
    assert R.win_cont(R.GOLDEN, 0.5) > 0.5 and abs(R.win_cont(0.3, 0.3) - 0.5) < 1e-12
    assert [round((k - 1) / 100, 2) for k in R.symmetric_equilibria(100)] == [0.62]


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "reroll.cpp"))
    out = subprocess.run([str(exe), "6"], capture_output=True, text=True, check=True).stdout.split("\n")
    r = {(l.split()[0], l.split()[1] if l.startswith("br") else ""): l.split() for l in out if l}
    assert r[("eq", "")][1:] == ["4", "5"]
    for k in range(1, 8):
        assert [int(x) for x in r[("br", str(k))][2:]] == R.best_responses(k)[0]
    assert abs(float(r[("cont", "")][1]) - R.GOLDEN) < 1e-9
