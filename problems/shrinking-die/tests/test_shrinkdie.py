import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import shrinkdie as D  # noqa: E402
import cpprun  # noqa: E402


def test_k20_and_k5():
    rows = D.backward(100, 20)
    assert [t for _, t, _ in rows] == [48, 35, 22, 11, 1]
    assert [v for _, _, v in rows][::-1][:2] == [F(21, 2), F(87, 4)]
    assert abs(float(rows[0][2]) - 61.603309375) < 1e-12
    r5 = D.backward(100, 5)
    assert abs(float(r5[0][2]) - 75.6724) < 1e-4 and r5[0][1] == 72 and float(r5[1][2]) > 70
    assert abs(D.approx(100, 1) - float(D.value(100, 1))) < 0.2


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "shrinkdie.cpp"))
    out = subprocess.run([str(exe), "100", "20"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0].split()[:2] == ["100", "48"] and abs(float(out[0].split()[2]) - 61.603309375) < 1e-8
