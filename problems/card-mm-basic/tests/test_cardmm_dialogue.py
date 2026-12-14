import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cardmm as C  # noqa: E402
import cardmm_dialogue as D  # noqa: E402


def test_hand_formulas_match_enumeration():
    m = D.min_dice_by_hand()
    assert m["e3"] == C.min_dice()[0] == F(3913, 800)
    assert m["e12_20"] == C.min_dice((12, 20))[0] and m["e12_40"] == C.min_dice((12, 40))[0]
    assert abs(m["cont"] - 4.38) < 1e-9
    assert D.d8_variants()["max"] == F(93, 16)
    for first, pay in ((True, 16.803), (False, 12.481)):
        rows, e = D.diamonds_by_hand(first)
        assert abs(float(e) - C.stats([C.parse("8♦" if first else "8♠")])["X3 24/方块数"][0]) < 1e-9
        assert abs(float(e) - pay) < 1e-3 and sum(r[2] for r in rows) == 1
    e, p = D.club_min_by_hand()
    assert abs(float(e) - C.stats([C.parse("8♦")])["X4 梅花最小点数"][0]) < 1e-9 and sum(p) == 1


def test_black_sum_identity_and_last_card_formula():
    ok, mean, sd = D.black_sum_identity()
    assert ok and abs(mean - 11) < 1e-9
    pos, price = D.position_after(3)
    last = D.last_card_formula(pos, price)
    for (v, s), x in last.items():
        if s == "♥":
            assert x == -41.5
        elif s == "♦":
            assert x == -53.5
        else:
            assert x == 58.5 - v + {(1, "♣"): 2, (2, "♣"): 1}.get((v, s), 0)
    # 和 cardmm 的“按牌”条件期望一致（最后一张时条件期望就是这张牌的盈亏）
    by_card = C.mock()[0][3]["split"]["按牌"]
    assert all(abs(by_card[c] - last[c]) < 1e-9 for c in last)


def test_hedges_reduce_risk():
    for n in range(4):
        pos, price = D.position_after(n)
        r, b = D.joint_hedge(n, pos, price)
        assert D.risk(n, pos, price, r, b)["sd"] <= D.risk(n, pos, price)["sd"] + 1e-12
    pos, price = D.position_after(3)
    assert D.risk(3, pos, price, 50.5, -2.5)["sd"] > D.risk(3, pos, price, 50.5, 0)["sd"]   # 分开算的“赌小”反而加风险
    assert D.risk(3, pos, price, 50.5, 1.5)["sd"] < D.risk(3, pos, price, 50.5, 0)["sd"]


def test_extensions():
    # 对手可能偷看了牌：半宽越大越好，知情者越多要越宽；半宽 2 约在 alpha 0.43 时打平
    assert D.informed_ev(2, 0) == 2
    hs = [D.informed_breakeven(a) for a in (0.1, 0.2, 0.3, 0.5)]
    assert all(x < y for x, y in zip(hs, hs[1:]))
    assert abs(D.informed_ev(2, 0.43)) < 0.1
    # 赌注净赚两倍：对冲金额是差的三分之一；每块钱期望 17/37
    m0, s0, _ = D.last_bet_two_to_one(0)
    m1, s1, _ = D.last_bet_two_to_one(33.5)
    assert s1 < 6 and abs(m1 - m0 - 33.5 * 17 / 37) < 1e-9
    assert D.last_bet_two_to_one(100)[1] > s1
