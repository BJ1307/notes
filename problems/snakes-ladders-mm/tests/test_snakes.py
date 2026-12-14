import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import snakes as S        # noqa: E402


def test_expected_rolls():
    assert abs(S._E("5x5")[1] - S.renewal(24)) < 1e-3                 # 无蛇无梯：(24 + 5/3)/3.5
    assert abs(S._E("10x10")[1] - 30.634) < 1e-3
    assert abs(S._E("8x8 蛇 60→21")[1] - 22.946) < 1e-3
    assert abs(S._E("8x8 梯 50→62")[1] - 17.531) < 1e-3
    # 手算：基数 − 梯子 (2/7)(53/3.5) + 蛇 0.4 × 53/3.5，误差在 0.2 以内
    hand = S.renewal(99) - 2 / 7 * 53 / 3.5 + 0.4 * 53 / 3.5
    assert abs(hand - S._E("10x10")[1]) < 0.2


def test_one_roll_information():
    E = S._E("10x10")
    ch = S.jumps_after(100, {26: 79, 84: 31}, 40, E)
    assert all(abs(c - (1 - k / 3.5)) < 1e-3 for k, c in zip(range(1, 7), ch))   # 普通格子：1 − k/3.5
    assert max(map(abs, ch)) < 0.75
    assert min(S.jumps_after(100, {26: 79, 84: 31}, 20, E)) < -10                  # 梯子底前面：掷 6 跳上去


def test_visits_and_exact_A_edge():
    v = S.visits(25, {})
    assert abs(sum(v.values()) - S._E("5x5")[1]) < 1e-9                         # 停留次数之和 = 掷的次数
    r = S.simulate("5x5", "A", 20000, seed=3)
    assert abs(r["mean"] - S.expected_pnl_A("5x5")) < 0.1


def test_unload_offsets_hit_the_right_rolls():
    ch = [1 - k / 3.5 for k in range(1, 7)]
    for f, n in ((1, 1), (2, 2), (3, 3)):
        assert sum(c > S.UNLOAD[f] for c in ch) == n


def test_b_reduces_risk_10x10():
    res = json.loads((ROOT / "code" / "data" / "results.json").read_text())["10x10"]
    assert res["AB_f2"]["sd"] < res["A"]["sd"] * 0.75
    assert res["AB_f2"]["mean"] > res["A"]["mean"] - 2.5
    assert abs(res["A_exact"] - 0.75 * res["ET"]) < 1e-9


def test_extensions():
    ex = S.rolls_variant(25, exact=True)
    assert all(abs(ex[25 - d] - 6) < 1e-9 for d in range(1, 7))            # 离终点 6 格以内都是 6
    assert abs(ex[1] - ((18 + 5 / 3) / 3.5 + 6)) < 0.01
    assert abs(S.rolls_variant(25, dice=2)[1] - (24 + (35 / 6 + 49 - 7) / 14) / 7) < 0.01
    assert abs(S.rolls_variant(25)[1] - S.renewal(24)) < 0.001
