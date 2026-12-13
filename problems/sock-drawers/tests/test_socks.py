import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import socks as S  # noqa: E402
import cpprun  # noqa: E402


def test_all_three():
    assert len(S.layouts()) == 21
    assert S.blind_guarantee() == 4
    assert all(S.expected_pairs(x) == S.formula_pairs(x) == F(x * (x - 1), 10) for x in range(7))
    assert S.identify_minimax() == 4


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "socks.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    assert all(abs(float(l.split()[1]) - float(l.split()[2])) < 1e-9 for l in out if l)
