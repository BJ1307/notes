import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import redblue as RB  # noqa: E402


def test_hand_example_and_formula():
    assert abs(RB.value(1, 10, "flip") - 2) < 1e-12           # 停在 4 分，期望 2
    assert abs(RB.value(1, 10, "zero") - 30 / 11) < 1e-12     # 清零规则：停在 5 分
    for r in range(0, 9):
        for b in range(0, 25):
            for rule in ("flip", "zero"):
                k = RB.threshold(r, b, rule)                  # 公式给的停点和动态规划一致
                assert RB.policy(r, b, rule) == k
                assert abs(RB.value(r, b, rule) - RB.ev_fixed(r, b, k, rule)) < 1e-9


def test_extensions():
    k, ev = RB.replacement(0.9, "flip")
    assert k == 5 and abs(ev - (5 * 0.9 ** 5 - 0.1 * sum(j * 0.9 ** j for j in range(5)))) < 1e-12
    k, ev = RB.replacement(0.9, "zero")
    assert k == 9 and abs(ev - 9 * 0.9 ** 9) < 1e-12
    pig = {h: RB.pig_turn(h) for h in range(15, 27)}
    assert max(pig, key=pig.get) in (20, 21) and abs(pig[20] - pig[21]) < 1e-12      # hold at 20：20、21 一样好
    assert abs(RB.continuing(1, 1) - 0.5) < 1e-12 and abs(RB.continuing(2, 2) - 2 / 3) < 1e-12
    assert abs(RB.bridge_max(2) - 5 / 6) < 1e-12
    for n in range(1, 15):
        assert RB.continuing(n, n) <= RB.bridge_max(n) + 1e-12


def test_nine_black_one_red():
    from fractions import Fraction as Fr
    assert abs(RB.value(1, 9, "zero") - 2.5) < 1e-12 and RB.threshold(1, 9, "zero") == 5
    assert abs(RB.value(1, 9, "flip") - 1.8) < 1e-12 and RB.threshold(1, 9, "flip") == 3
    assert abs(RB.ev_fixed(1, 9, 4) - 1.8) < 1e-12
    assert RB.flip_continue(9) == (Fr(5), 5)
