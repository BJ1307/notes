import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import paths as PA  # noqa: E402


def test_count():
    total, table = PA.count_lines()
    assert total == 39371 and table[1] == [2, 3, 3, 3, 2] and table[-1] == [5275, 9136, 10549, 9136, 5275]
    assert PA.expected_lines() == F(39371, 10 ** 10)
    assert PA.simulate(1.0, 5, 10, 5, 0) == 39371


def test_at_least_one():
    p1 = PA.p_at_least_one()
    e = PA.expected_lines()
    assert 0.5 < float(p1 / e) < 0.51
    assert PA.p_at_least_one(F(1, 10), 1, 2) == F(1, 100)
    assert abs(PA.simulate(0.9, 5, 10, 1, 0) - PA.simulate(0.9, 5, 10, 1, 0)) == 0
    assert abs(PA.growth_rate(5) - (1 + 3 ** 0.5)) < 1e-12


def test_second_moment():
    e = PA.expected_lines()
    m2 = PA.second_moment()
    assert m2 >= e
    p1 = PA.p_at_least_one()
    assert e * e / m2 <= p1 <= e                      # 二阶矩下界 ≤ P(N ≥ 1) ≤ 期望
    assert PA.second_moment(F(1), 5, 3) == 35 ** 2      # p = 1 时就是条数的平方
    assert 12 < float(PA.single_swap_neighbors()) < 13.5
