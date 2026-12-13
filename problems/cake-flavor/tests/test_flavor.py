import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import flavor as Fl  # noqa: E402
import cpprun  # noqa: E402


def test_dp():
    v, e, D = Fl.summary(9, 1)
    assert abs(v - 72) < 1e-9 and abs(e - 1) < 1e-9 and D == 1
    assert Fl.summary(90, 10)[2] == 2 and Fl.summary(900, 100)[2] == 3
    assert Fl.summary(90000, 10000)[2] == 6


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "flavor.cpp"))
    out = subprocess.run([str(exe), "90", "10", "2", "400000"], capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(out[1]) - Fl.summary(90, 10)[0]) < 3
