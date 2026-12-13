import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import coinguess as G  # noqa: E402
import cpprun  # noqa: E402


def test_values():
    assert G.ev_uniform() == G.ev_uniform_closed()
    assert abs(float(G.ev_uniform()) - 47.5573) < 1e-3
    assert [G.gain_uniform(t) for t in range(5)] == [0, F(1, 3), F(1, 3), F(2, 5), F(2, 5)]
    assert abs(G.ev_given_p(0.5)) < 1e-12 and abs(G.ev_given_p(1.0) - 99) < 1e-9
    assert abs(G.break_even() - 0.576) < 1e-3


def test_cpp_simulation():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "coinguess.cpp"))
    u = float(subprocess.run([str(exe), "300000"], capture_output=True, text=True, check=True).stdout)
    h = float(subprocess.run([str(exe), "300000", "0.5"], capture_output=True, text=True, check=True).stdout)
    assert abs(u - 47.557) < 0.3 and abs(h) < 0.1


def test_more_followups():
    from math import log
    assert abs(G.learning_loss(100) - (50 - float(G.ev_uniform()))) < 1e-9
    loss = G.learning_loss(10**6)
    assert abs(loss - 7.0429) < 1e-3 and abs(loss - 0.5 * log(10**6)) < 0.2     # 约 ½ ln n
    assert abs(G.ev_given_p(2 / 3) - 30.3366) < 1e-3                               # p = 2/3 但不知道：跟多数
