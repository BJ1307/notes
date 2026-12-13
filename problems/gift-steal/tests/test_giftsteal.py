import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import giftsteal as G  # noqa: E402
import cpprun  # noqa: E402


def test_threshold_and_value():
    t = G.threshold()
    assert G.p2_steal(t) == G.p2_draw(t) == F(75, 2)
    assert all(G.p2_steal(v) >= G.p2_draw(v) for v in range(38, 101))
    assert all(G.p2_steal(v) < G.p2_draw(v) for v in range(0, 37))
    assert G.p2_value() == F(4475, 96)
    sim = G.simulate(200000)
    assert abs(sim[1] - float(G.p2_value())) < 0.3


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "giftsteal.cpp"))
    out = subprocess.run([str(exe), "100000"], capture_output=True, text=True, check=True).stdout.split("\n")
    for line in out:
        if line:
            v, s, d = map(float, line.split())
            assert abs(s - float(G.p2_steal(v))) < 0.6 and abs(d - float(G.p2_draw(v))) < 0.6
