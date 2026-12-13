import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import signflip as S  # noqa: E402
import cpprun  # noqa: E402


def test_estimators():
    X, Y = S.simulate(20000, beta=1.5, seed=1)
    assert abs(S.ols_slope(X, Y)) < 0.05
    b, s2 = S.square_regression(X, Y)
    assert abs(b - 1.5) < 0.05 and abs(s2 - 0.25) < 0.1
    be, se = S.em(X, Y)
    assert abs(abs(be) - 1.5) < 0.02 and abs(se - 0.5) < 0.02
    assert S.fourth_cumulant_W(0.0) == 0 and abs(S.fourth_cumulant_W(2.0) + 32) < 1e-12


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "signflip.cpp"))
    out = subprocess.run([str(exe), "400000", "1.5", "1.0"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert abs(float(out[0].split()[1])) < 0.02 and abs(float(out[1].split()[1]) - 1.5) < 0.03
    assert abs(float(out[2].split()[1]) + 2) < 0.15
