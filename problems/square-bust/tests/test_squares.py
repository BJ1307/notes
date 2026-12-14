import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import squares as S  # noqa: E402


def test_main():
    V, act = S.main_dp()
    assert V[0] == F(2393, 648)
    assert all(act[s] == "掷" for s in range(8)) and act[8] == "一样" and all(act[s] == "停" for s in range(9, 40))
    d = S.main_distribution(8)
    assert sum(d.values()) == 1 and d[0] == F(50, 81) and sum(k * p for k, p in d.items()) == V[0]


def test_square_followup():
    V, act = S.square_dp()
    assert abs(V[0] - 7.175499312767) < 1e-9
    assert S.stop_blocks(act) == [(30, 31), (43, 45), (58, 62), (75, 80), (94, 99), (115, 120)]
    V9, act9 = S.square_dp(smallest=9)                         # 另一份面经：1 和 4 不出局
    assert S.stop_blocks(act9) == S.stop_blocks(act) and abs(V9[0] - 11.675028) < 1e-5
    ola = S.policy_value(lambda s: S.one_step_square(s) > 0)     # 只看一步不是最优
    assert ola < V[0] - 0.5


def test_extensions():
    # 拓展 1：阈值 = 安全点数之和 / 出局点数个数
    for b, thr in (({1, 4}, 8), ({1}, 20), ({6}, 15), ({5, 6}, 5), ({1, 2}, 9)):
        V, fs = S.general_dp(b)
        assert fs == thr
    assert S.general_dp({1, 4})[0][0] == F(2393, 648)
    assert abs(float(S.general_dp({1})[0][0]) - 8.1418) < 1e-4          # 和 red-blue-stop 的 Pig 一回合一致
    # 拓展 2：越过时平均多 5/3；W 和手算一致；从 81 起停区是整段 6 格
    assert S.overshoot_mean() == F(5, 3)
    V, act = S.square_dp(cap=6000)
    for k in range(7, 13):
        assert abs(S.past_square_value(V, k) - (k * k + 2 * k - 10 / 3)) < 0.05
    assert act[63] == "掷" and act[80] == "停"
    bl = S.stop_blocks(act, upto=1300)
    assert all(b - a == 5 for a, b in bl if b >= 75) and bl[:3] == [(30, 31), (43, 45), (58, 62)]
    # 考官问法：出局概率 50/81，平均掷 50/27 次
    q = {s: F(1) for s in range(8, 15)}
    n = {s: F(0) for s in range(8, 15)}
    for s in range(7, -1, -1):
        q[s] = sum(q[s + r] for r in S.SAFE) / 6
        n[s] = 1 + sum(n[s + r] for r in S.SAFE) / 6
    assert 1 - q[0] == F(50, 81) and n[0] == F(50, 27)
