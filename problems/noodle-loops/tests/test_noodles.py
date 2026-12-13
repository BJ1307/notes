import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import noodles as N  # noqa: E402
import cpprun  # noqa: E402


def test_formula():
    e = float(N.expected_loops(50))
    assert abs(e - 2.937774848) < 1e-6 and abs(N.approx(50) - e) < 0.01
    d = N.distribution(50)
    assert abs(sum(d) - 1) < 1e-12 and abs(sum(j * p for j, p in enumerate(d)) - e) < 1e-9
    assert abs(N.simulate(50, 4000) - e) < 0.1


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "noodles.cpp"))
    out = subprocess.run([str(exe), "50", "200000"], capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(out[1]) - float(out[2])) < 0.02
