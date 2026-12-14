import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import buttons as B  # noqa: E402


def test_two_rounds_six_fifths():
    assert abs(B.best_value(2) - 1.2) < 1e-12               # 所有自适应策略里最大是 6/5
    assert abs(B.best_value(1)) < 1e-12                     # 只有一轮时期望总是 0
    plays = [B.play(0b000111, a) for a in B.cases()]        # 按 3 个，再按同一半或另一半
    assert abs(sum(x + y for x, y in plays) / 20 - 1.2) < 1e-12
    assert all(abs(B.by_size()[k] - B.hyper_formula(k)) < 1e-12 for k in range(7))


def test_extensions():
    assert abs(B.hyper_formula(3, 8, 4) - 72 / 56) < 1e-12 and abs(B.hyper_formula(4, 8, 4) - 72 / 70) < 1e-12
    assert abs(B.four_rounds_simple() - 3.9) < 1e-12
    assert abs(B.best_value(3) - 2.4) < 1e-9 and B.best_value(4) > B.four_rounds_simple() > 3.6


def test_iid_followup():
    from fractions import Fraction as F
    means = [B.iid_value(s)[0] for s in range(1, 7)]
    assert means == [F(1, 2), F(1, 2), F(3, 4), F(3, 4), F(15, 16), F(15, 16)]
    assert B.iid_value(5)[1] == F(25, 2) - F(15, 16) ** 2 and B.iid_value(6)[1] == 15 - F(15, 16) ** 2
