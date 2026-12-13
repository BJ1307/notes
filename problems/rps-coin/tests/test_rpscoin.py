import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import rpscoin as R  # noqa: E402
import cpprun  # noqa: E402


def test_value():
    v, p, q = R.exact_half()
    assert v == F(1, 6)
    assert min(R.payoff(p, [int(j == k) for j in range(3)]) for k in range(3)) == F(1, 6)   # 你保证 1/6
    assert max(R.payoff([int(j == k) for j in range(3)], q) for k in range(3)) == F(1, 6)   # 对手保证不超过 1/6
    for h, exp in ((0.2, 0.0), (0.5, 1 / 6), (0.6, 0.6 - 1 / 3), (0.8, 0.6), (1.0, 1.0)):
        assert abs(R.value_lp(h)[0] - exp) < 1e-9


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "rpscoin.cpp"))
    for h in ("0.5", "0.6", "0.8"):
        out = subprocess.run([str(exe), h, "600"], capture_output=True, text=True, check=True).stdout.split()
        assert abs(float(out[1]) - R.value_lp(float(h))[0]) < 1e-3
