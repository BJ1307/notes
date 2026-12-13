import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import threeboxes as B  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert B.fixed(3, 2) == F(4, 3)
    assert B.optimal(3)[0] == F(3, 2)
    assert max(B.fixed(3, k) for k in range(1, 10)) == F(4, 3)      # 固定扔几个都不如随时停
    for n in range(1, 30):
        assert B.optimal(n)[0] == B.formula(n)
    assert abs(float(B.formula(2000)) / 2000 - B.limit_ratio()) < 1e-3


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "threeboxes.cpp"))
    for n in (3, 5, 8):
        two, opt, sim = map(float, subprocess.run([str(exe), str(n), "200000"], capture_output=True, text=True, check=True).stdout.split())
        assert abs(two - float(B.fixed(n, 2))) < 1e-6
        assert abs(opt - float(B.formula(n))) < 1e-6
        assert abs(sim - opt) < 0.02
