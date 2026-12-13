import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import deck as D  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert D.value(D.proportional()) == 15 == D.upper_bound()
    assert D.best_with_size(15) == (F(15), {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})
    assert D.best_with_size(16)[0] < 15 and D.best_with_size(5)[0] == 10


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "deck.cpp"))
    out = subprocess.run([str(exe), "15", "200000"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0].split()[2:] == ["1", "2", "3", "4", "5"] and abs(float(out[0].split()[1]) - 15) < 1e-9
    for line in out[1:6]:
        assert abs(float(line.split()[2]) - 15) < 0.3
