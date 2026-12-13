import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import slots as S  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert S.single_play_value(4) == 0 and S.single_play_value(20) == 4
    assert S.posterior_good(3) == F(1, 9)
    assert abs(float(S.expected_max_good_iid()) - 19) < 1e-5 and S.expected_max_good_fixed() == F(210, 11)
    assert S.best_k(10**4) == 10 and S.best_k(10**6) == 16
    for T in (10**3, 10**4, 10**6):
        assert abs(S.best_k(T) - S.rule_of_thumb(T)) < 1.5


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "slots.cpp"))
    out = subprocess.run([str(exe), "10000", "4000"], capture_output=True, text=True, check=True).stdout.split("\n")
    vals = {int(l.split()[1]): float(l.split()[2]) for l in out if l.startswith("k ")}
    assert abs(vals[10] - S.expected_profit(10**4, 10) / 10**4) < 0.1
