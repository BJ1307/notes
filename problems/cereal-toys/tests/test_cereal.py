import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cereal as T  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert T.expected_distinct() == F(61741, 15625)
    d = T.distribution()
    assert sum(d.values()) == 1 and sum(k * p for k, p in d.items()) == T.expected_distinct()
    assert T.brute(4, 5) == T.expected_distinct(4, 5) and T.brute(5, 7) == T.expected_distinct()
    assert T.boxes_for_all() == F(137, 12)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cereal.cpp"))
    f, sim = map(float, subprocess.run([str(exe), "5", "7", "400000"], capture_output=True, text=True, check=True).stdout.split())
    assert abs(f - 3.951424) < 1e-6 and abs(sim - f) < 0.01
