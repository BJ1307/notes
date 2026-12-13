import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import rolls as R  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert R.emax() == F(31, 6)
    assert R.dist() == {4: F(1, 3), 5: F(1, 6), 6: F(1, 2)}
    for n in range(2, 12):
        for t in range(1, n + 1):
            assert R.emax(n, t) == R.emax_chain(n, t)
    assert R.rolls_given_even() == F(3, 2)
    m, k = R.simulate(100_000, seed=2)
    assert abs(m - 31 / 6) < 0.02 and abs(k - 1.5) < 0.03


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "rolls.cpp"))
    for n, t in ((6, 4), (6, 1), (10, 3)):
        f, sim = map(float, subprocess.run([str(exe), str(n), str(t), "400000"], capture_output=True, text=True, check=True).stdout.split())
        assert abs(f - float(R.emax(n, t))) < 1e-6 and abs(sim - f) < 0.02
