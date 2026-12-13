import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import minusten as M  # noqa: E402
import cpprun  # noqa: E402


def test_strategies():
    assert all(M.worst(M.pair(k))[0] == 0 for k in range(81, 91))
    assert all(M.worst(M.pair(k))[0] < 0 for k in range(1, 81))
    assert M.worst(M.uniform(81, 100))[0] == 0
    assert all(M.against(M.uniform(81, 100), b) > 0 for b in range(1, 81))      # 80 以下都会输
    assert M.worst(M.uniform(80, 100), "small")[0] == 0 and M.worst(M.uniform(82, 100), "large")[0] == 0
    assert all(M.payoff(a, b) == M.circle_relation(a, b) for a in range(81, 101) for b in range(81, 101))
    assert abs(M.lp_value()[0]) < 1e-9


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "minusten.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["pair_ok", "81", "90", "uniform_worst_x20", "0"]
