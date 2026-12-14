import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import wallet as W  # noqa: E402


def test_symmetric_equilibrium():
    assert W.payoffs(W.symmetric, W.symmetric) == (F(35, 36), F(35, 36))
    assert W.is_equilibrium(W.symmetric, W.symmetric)
    assert not W.is_equilibrium(W.naive, W.naive)               # 天真出价不是均衡
    for d in W.DICE:                                            # 最优退出价是 (2d − 2, 2d + 2) 一整段，2d 在正中
        _, ts = W.best_interval(d, W.symmetric)
        assert min(ts) == (0 if d == 1 else 2 * d - F(7, 4)) and (max(ts) == 2 * d + F(7, 4) or d == 6)


def test_asymmetric_family():
    for lam in (F(3, 2), F(3), F(6)):
        s1, s2 = W.asymmetric(lam)
        assert W.is_equilibrium(s1, s2)
    a, b = W.payoffs(*W.asymmetric(3))
    c, d = W.payoffs(*W.asymmetric(F(3, 2)))
    assert a == d and b == c                                    # λ 和 λ/(λ−1) 互为镜像


def test_extensions():
    # 拓展 1：对手天真时的最优反应
    assert W.payoffs(W.best_vs_naive, W.naive) == (F(3, 4), F(11, 4))
    assert W.payoffs(W.symmetric, W.naive)[0] == F(25, 36)
    for d in W.DICE:
        m, _ = W.best_interval(d, W.naive, [F(k, 4) for k in range(0, 81)])
        assert m == max(F(0), F(d) - F(7, 2))
    # 第 2、3 问的手算
    assert W.payoffs(W.naive, W.naive) == (F(35, 72), F(35, 72))
    assert sum(max(a, b) - F(7, 2) for a in W.DICE for b in W.DICE) == 35
    # 拓展 2：三个人，每人 35/72；赢家赚最大减第二大
    assert W.three_player_payoff() == [F(35, 72)] * 3
    assert F(1071, 216) - F(7, 2) == F(315, 216)
    for dice in ((6, 2, 4), (3, 3, 1), (5, 1, 1)):
        u = W.clock3(dice, [W.eq3] * 3)
        s = sorted(dice)
        assert sum(u) == s[2] - s[1]
