import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import seats as S  # noqa: E402


def test_followups():
    assert S.long_run(S.everyone({5}))[0] == [F(34, 5)] * 5          # 都在 5 号位 claim：每人 6.8
    assert S.long_run(S.everyone({2}))[0] == [F(31, 5)] * 5
    strat = S.everyone({2}); strat[0] = set()
    assert S.long_run(strat, 0)[0][0] == 9                           # 追问 1：你在 2 号位不 claim，座位冻结，永远 9
    assert [S.deviation_average(k) for k in (4, 5)] == [F(27, 4), F(34, 5)]


def test_stability():
    assert S.is_stable({5})[0]
    assert not any(S.is_stable({k})[0] for k in (2, 3, 4))


def test_extensions():
    # 拓展 1：1 号位的钱 p，其余 9、8、7、6：稳定当且仅当 6 ≤ p ≤ 11
    assert [p for p in range(1, 25) if S.stable_last_seat([p, 9, 8, 7, 6])] == list(range(6, 12))
    assert S.cycle_average([20, 9, 8, 7, 6], 4) == F(37, 4) and S.cycle_average([20, 9, 8, 7, 6], 5) == F(44, 5)
    # 原题和一般函数一致
    assert S.long_run_general([10, 9, 8, 7, 6], [{5}] * 5)[0] == F(34, 5)
    # 拓展 2：n 人、奖金 c − j：稳定当且仅当 n(n−1)/2 ≤ c ≤ n(n+1)/2（c 从 n + 1 起试）
    for n in range(3, 7):
        ok = [c for c in range(n + 1, n * (n + 1) // 2 + 5) if S.stable_last_seat([c - j for j in range(1, n + 1)])]
        assert ok == list(range(max(n + 1, n * (n - 1) // 2), n * (n + 1) // 2 + 1))
