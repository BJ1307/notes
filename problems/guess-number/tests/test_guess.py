import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import guess as G  # noqa: E402
import cpprun  # noqa: E402


def test_uniform():
    cost, roots = G.optimal([F(1, 11)] * 11)
    assert cost[(1, 11)] == 3 and roots[(1, 11)] == [4, 5, 6, 7, 8]
    assert all(G.uniform_total(m) == G.level_bound(m) for m in range(1, 40))
    fg = G.first_guess_costs([F(1, 11)] * 11)
    assert fg[3] == fg[9] == F(35, 11) and fg[1] == F(40, 11)


def test_skewed():
    p = G.skewed()
    cost, roots = G.optimal(p)
    assert cost[(1, 11)] == F(68, 25) and roots[(1, 11)] == [4, 5]
    fg = G.first_guess_costs(p)
    assert fg[1] == F(137, 50) and fg[6] == F(139, 50)
    assert roots[(1, 3)] == [1] and roots[(1, 4)] == [1] and roots[(2, 4)] == [3]
    assert G.threshold() == F(7, 17)
    assert abs(G.simulate(p, roots, games=20000, seed=4) - 2.72) < 0.03


def test_cpp():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "guess.cpp")
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    a, b, t = out[0].split(), out[1].split(), float(out[2])
    assert abs(float(a[0]) - 3) < 1e-9 and a[1:] == ["4", "5", "6", "7", "8"]
    assert abs(float(b[0]) - 2.72) < 1e-9 and b[1:] == ["4", "5"]
    assert abs(t - 7 / 17) < 1e-8
