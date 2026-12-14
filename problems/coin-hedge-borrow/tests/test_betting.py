import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import betting as B  # noqa: E402


def test_prices_hedge_and_kelly():
    assert B.PI_H == Fr(2, 5) and B.PI_T == Fr(5, 9) and B.RF == Fr(2, 43)
    h, t = 18, 25                                              # 对冲：两种结果一样
    assert h * B.B1 - t == -h + t * B.B2 == 2 and Fr(2, h + t) == B.RF
    assert B.kelly_single() == Fr(1, 6)
    h, t, H, T = B.best(0)
    assert abs(h - 50) < 1e-9 and abs(t - 50) < 1e-9 and abs(H - 125) < 1e-9 and abs(T - 90) < 1e-9


def test_borrowing_matches_bruteforce():
    for rule in ("kelly", "neutral"):
        _, (b, h, t, H, T) = B.brute(rule, step=10)
        hh, tt, HH, TT = B.best(400, rule=rule)
        assert b == 400 and abs(h - hh) < 0.5 and abs(H - HH) < 1.0   # 公式和穷举一致：都借 400
    vals = {b: B.pv_wealth(b) for b in range(0, 801, 100)}
    assert max(vals, key=vals.get) == 400                          # 现值财富在 400 最大：借钱和风险偏好无关


def test_extensions():
    _, (b, h, t, H, T) = B.brute_general(0.45)
    pv = B.pv_wealth(400)
    assert b == 400 and abs(H - pv * 0.45 / 0.4) < 1.5 and abs(T - pv * 0.55 / (5 / 9)) < 1.5
    _, (b, h, t, H, T) = B.brute_general(0.5, b2=0.6)
    assert b == 0 and t == 0 and abs(h - 100 / 6) < 1
