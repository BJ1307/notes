import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cereal as T  # noqa: E402


def test_values():
    assert T.expected_distinct() == F(61741, 15625)
    d = T.distribution()
    assert sum(d.values()) == 1 and sum(k * p for k, p in d.items()) == T.expected_distinct()
    assert T.brute(4, 5) == T.expected_distinct(4, 5) and T.brute(5, 7) == T.expected_distinct()
    assert T.boxes_for_all() == F(137, 12)
    assert d[5] == F(16800, 78125) and T.stirling2(7, 5) == 140


def test_extensions():
    for p in ([F(1, 5)] * 5, [F(1, 10)] + [F(9, 40)] * 4, [F(1, 2)] + [F(1, 8)] * 4):
        assert T.expected_distinct_weighted(p) == T.brute_weighted(p)
    assert T.expected_distinct_weighted([F(1, 5)] * 5) == T.expected_distinct()
    assert abs(float(T.expected_distinct_weighted([F(1, 10)] + [F(9, 40)] * 4)) - 3.850008) < 1e-6
    m, v = T.collect_all_moments(5)
    assert m == F(137, 12) and v == F(3625, 144)
    d = T.collect_all_dist(5, 400)
    assert abs(float(sum(d.values())) - 1) < 1e-12
    mean = sum(n * q for n, q in d.items())
    assert abs(float(mean - m)) < 1e-9 and max(d, key=d.get) == 8
    assert d[5] + d[6] + d[7] == F(16800, 78125)
    assert abs(float(sum(q for n, q in d.items() if n <= 11)) - 0.6064) < 1e-4
    assert abs(float(T.expected_distinct(5, 11)) - 4.5705) < 1e-4
