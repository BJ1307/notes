import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import hourglass as H  # noqa: E402


def test_nine_minutes_from_zero():
    best = H.intervals(4, 7, 30)
    assert best[9] == (0, 9)                                  # 9 分钟可以从 0 开始量，所以最少 9 分钟
    assert H.simulate(H.PLAN) == [0, 4, 7, 8, 9]              # 计划里每个动作都发生在事件时刻
    assert all(e - s == d and s >= 0 for d, (s, e) in best.items())


def test_extensions():
    assert H.simulate([(0, {0, 1}), (7, {0}), (11, {0}), (15, set())], 7, 11) == [0, 7, 11, 15]
    assert H.intervals(7, 11, 40)[15] == (0, 15)
    assert H.simulate([(0, {0, 1}), (5, {0}), (8, {0, 1}), (11, {1}), (14, set())], 5, 8) == [0, 5, 8, 11, 14]
    assert H.intervals(5, 8, 40)[9] == (5, 14)                 # 5 和 8：9 分钟不能从 0 开始，最早 5 到 14
    for a, b in ((4, 7), (7, 11)):                             # 两种存法的公式都能从 0 开始量
        best = H.intervals(a, b, 40)
        if b - a <= a:
            assert best[2 * b - a][0] == 0
        if 2 * a > b:
            assert best[4 * a - b][0] == 0
