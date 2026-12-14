import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import coinguess as G  # noqa: E402


def test_values():
    assert G.ev_uniform() == G.ev_uniform_closed()
    assert abs(float(G.ev_uniform()) - 47.5573) < 1e-3
    assert [G.gain_uniform(t) for t in range(5)] == [0, F(1, 3), F(1, 3), F(2, 5), F(2, 5)]
    assert abs(G.ev_given_p(0.5)) < 1e-12 and abs(G.ev_given_p(1.0) - 99) < 1e-9
    assert abs(G.break_even() - 0.576) < 1e-3


def test_simulation():
    assert abs(G.simulate(20000, seed=3) - 47.56) < 0.6
    assert abs(G.simulate(20000, seed=4, p=0.5)) < 0.4


def test_learning_loss():
    from math import log
    assert G.learning_loss_exact(100) == 50 - G.ev_uniform()
    assert abs(G.learning_loss(100) - (50 - float(G.ev_uniform()))) < 1e-9
    loss = G.learning_loss(10**6)
    assert abs(loss - 7.0429) < 1e-3 and abs(loss - G.learning_loss_asym(10**6)) < 1e-5
    assert abs(G.learning_loss_asym(100) - 2.4378) < 1e-3
    assert abs(G.ev_given_p(2 / 3) - 30.3366) < 1e-3


def test_extensions():
    for w in (F(0), F(1, 2), F(3, 4), F(4, 5)):
        assert G.ev_mixture(w, 30) == (1 - w) * G.ev_uniform(30)
    assert abs(1 - 10 / float(G.ev_uniform()) - 0.7897) < 1e-4
    for c in (1, 2, 3):
        assert G.ev_skip_known(c) == F(100, 1 + c)
    assert G.ev_skip(1) == G.ev_uniform() == G.ev_skip(1, allow_skip=False)
    assert abs(float(G.ev_skip(2)) - 30.3727) < 1e-3 and abs(float(G.ev_skip(3, allow_skip=False)) + 4.8855) < 1e-3
    assert abs(float(G.ev_skip(3)) - 21.8994) < 1e-3
