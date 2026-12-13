import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import bold as B  # noqa: E402


def test_edges():
    e = B.edges()
    assert abs(e["庄"] - 0.01058) < 1e-4 and abs(e["闲"] - 0.01235) < 1e-4
    assert abs(e["和（8 赔 1）"] - 0.1436) < 1e-4 and abs(e["轮盘（任何注）"] - 1 / 37) < 1e-12


def test_strategies():
    pP = B.resolved(B.PLAYER, B.BANKER)
    assert abs(B.bold_even(0.5, pP) - pP) < 1e-12
    assert abs(B.bold_even(1 / 3, pP) - pP ** 2 / (1 - pP * (1 - pP))) < 1e-9
    assert B.one_shot(3) == F(12, 37) and B.one_shot(5) is None
    assert abs(B.bold_banker(750) - 0.49329) < 1e-4
    for n in range(4, 9):
        assert abs(B.longshot(1500 / n) - B.DP[n]) < 1e-3
        assert B.longshot(1500 / n) < float(B.roulette_bound(n))
