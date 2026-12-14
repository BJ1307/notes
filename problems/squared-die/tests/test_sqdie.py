import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import sqdie as SQ  # noqa: E402


def test_threshold():
    v0, first = SQ.optimal()
    assert first == 55 and abs(v0 - 23.2745005) < 1e-6
    assert SQ.value_with_threshold(55)[0] == SQ.value_with_threshold(56)[0]
    assert SQ.value_with_threshold(55)[0] > SQ.value_with_threshold(50)[0]


def test_stats_and_reset_variant():
    p, m, n = SQ.reach_stats(55)
    assert abs(float(p) - 0.367576) < 1e-6 and abs(float(m) - 63.3189) < 1e-4 and abs(float(n) - 3.79455) < 1e-5
    assert abs(float(p * m) - 23.2745005) < 1e-6
    for c in (1, 2, 3, 5):
        v0, stop = SQ.reset_game(c)
        assert stop == int(-(-(55 - 6 * c + v0) // 1))      # 门槛 = 不小于 55 − 6c + V(0) 的最小整数


def test_reset_variant_is_threshold_rule():
    for c in (1, 2, 5):
        V = SQ.reset_values(c)
        stop = SQ.reset_game(c)[1]
        assert all(V[s] > s for s in range(0, stop)) and all(V[s] == s for s in range(stop, len(V)))
