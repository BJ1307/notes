import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import rps as P  # noqa: E402


def test_expected_rounds():
    assert [P.expected_rounds(n) for n in (2, 3, 4, 5)] == [F(3, 2), F(9, 4), F(45, 14), F(157, 35)]
    out, stay = P.move_probs(5)
    assert stay == F(17, 27) and out == {1: F(5, 81), 2: F(10, 81), 3: F(10, 81), 4: F(5, 81)}


def test_indifference_and_sim():
    base = P.win_prob_vs_uniform(5, (F(1, 3),) * 3)
    assert base == P.win_prob_vs_uniform(5, (1, 0, 0)) == {"out": F(5, 27), "advance": F(5, 27), "replay": F(17, 27)}
    assert abs(P.simulate(5, 40000, 1) - 157 / 35) < 0.08
