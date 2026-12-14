import json
import sys
from fractions import Fraction as Fr
from math import exp, log
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import chips as K        # noqa: E402


def test_dice_markets():
    assert K.die_mean([Fr(1, 6)] * 6) == Fr(7, 2)
    assert K.die_mean(K.BIASED) == 4
    assert K.mm_ev(Fr(2, 3), 100, 102, Fr(7, 2)) == Fr(67, 2)          # 笔记里的 100 @ 102：33.5
    assert K.mm_ev_width(Fr(2, 3), 102, 2, Fr(7, 2)) == Fr(67, 2)
    for q in (Fr(1, 2), Fr(2, 3), Fr(9, 10)):
        assert K.max_fee(q, Fr(7, 2)) == Fr(5, 2)                       # 和 q 无关


def test_last_round_by_hand():
    # 只有公平 market、x = 40：下 20 最好，等价确定 sqrt(120 × 60) ≈ 84.85
    v = lambda s: 0.5 * log(max(80 + s, 2 * (40 + s))) + 0.5 * log(max(80 - s, 2 * (40 - s)))
    assert max(range(41), key=v) == 20 and abs(exp(v(20)) - (120 * 60) ** 0.5) < 1e-9


def test_dp_values():
    res = json.loads((ROOT / "code" / "data" / "results.json").read_text())
    assert abs(res["lin_all"]["ev"][5] - K.linear_all_in(5, 0.6)) < 1e-9
    assert abs(res["lin_fair"]["ev"][5] - (40 * 31 / 32 + 2 * 40 * 32 / 32)) < 1e-9   # 118.75
    assert abs(res["log_fair"]["ce"][1] - (120 * 60) ** 0.5) < 1e-6
    assert 105 < res["log_all"]["ce"][5] < 106.5
    assert res["log_all"]["stake"]["1"][40] == 32                     # 最后一轮在拐点上下得比凯利多
    assert abs(res["log_all"]["stake"]["1"][100] - 20) <= 1           # 远在拐点上方：x 的 20%


def test_extensions():
    import numpy as np
    from scipy.stats import norm
    for h, want in ((5, 3.96), (10, 1.67), (20, 0.17)):
        k = h / 10
        assert abs(2 * 10 * (norm.pdf(k) - k * norm.sf(k)) - want) < 0.01
    orig = K.util
    K.util = lambda w, kind: (np.asarray(w, float) >= 100).astype(float) if kind == "p100" else orig(w, kind)
    try:
        C, _, _, _ = K.solve(5, "p100", xmax=400)
    finally:
        K.util = orig
    assert 0.875 <= C[5][40] < 0.9
