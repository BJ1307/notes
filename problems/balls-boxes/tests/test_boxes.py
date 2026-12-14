import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import boxes as B  # noqa: E402


def test_blind_is_optimal():
    for T in (2, 4, 10, 30, 100):
        assert abs(B.optimal(T) - B.blind(T // 2, T // 2)) < 1e-9      # 看着盒子决定也赢不了“先放后取”
        assert abs(B.blind(T // 2, T // 2) - B.formula(T)) < 1e-9
    assert abs(B.formula(100) - 46.0205381306) < 1e-9


def test_followups():
    assert abs(B.m_boxes_exact(50, 2) - B.formula(100)) < 1e-9          # m = 2 就是主问题
    assert abs(B.m_boxes_exact(200, 5) - B.m_boxes_approx(200, 5)) < 0.05
    assert abs(B.walk_exact(60, 2) / B.walk_approx(60, 2) - 1) < 0.01
    assert abs(B.pq_exact(50, 0.5, 0.5) - B.formula(100)) < 1e-9


def test_extensions():
    from math import comb
    # 拓展 1：自己挑盒子放球，先放 50（各 25）最好，50 − 25·C(50,25)/2^50
    vals = {a: B.controlled_place(a) for a in range(40, 61, 2)}
    assert max(vals, key=vals.get) == 50
    assert abs(vals[50] - (50 - 25 * comb(50, 25) / 2 ** 50)) < 1e-9
    assert abs(vals[50] - 47.193) < 1e-3
    # 拓展 2：p = 0.7、q = 0.5，最优先放 46 次，比只看平均的 42 好
    best = max(range(20, 81), key=lambda a: B.pq_split(a, 100 - a, 0.7, 0.5))
    assert best == 46
    assert abs(B.pq_split(46, 54, 0.7, 0.5) - 40.449) < 1e-3
    assert abs(B.pq_split(42, 58, 0.7, 0.5) - 39.871) < 1e-3
    # 和主问题一致：p = q = 1/2 时 pq_split 就是先放 50 再取 50
    assert abs(B.pq_split(50, 50, 0.5, 0.5) - B.optimal(100)) < 1e-9
    # 考官问法：奇数回合、先放 40 再取 60
    assert abs(B.optimal(101) - 46.4807) < 1e-4
    assert abs(B.pq_split(50, 51, 0.5, 0.5) - B.optimal(101)) < 1e-9
    assert abs(B.pq_split(40, 60, 0.5, 0.5) - 39.918) < 1e-3
