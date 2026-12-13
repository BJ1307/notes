import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import gbdice as G  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert G.continue_game() == 7 and abs(float(G.continue_game_by_steps()) - 7) < 1e-12
    E, keep = G.up_to(3)
    assert E == [F(7, 2), F(17, 4), F(14, 3)] and keep == [1, 4, 5]
    assert G.continuous(2)[1] == F(5, 8)


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "gbdice.cpp"))
    out = subprocess.run([str(exe), "3", "400000"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert abs(float(out[0].split()[1]) - 7) < 0.05
    assert abs(float(out[3].split()[2]) - 14 / 3) < 1e-6
