import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import distinctfaces as D  # noqa: E402


def test_expected():
    assert D.expected_distinct() == F(50700551, 10077696)
    assert D.expected_distinct(2) == F(11, 6)
    for n in range(1, 6):
        assert D.brute(n) == D.expected_distinct(n)


def test_distribution():
    d = D.distinct_dist()
    assert sum(d.values()) == 1
    assert sum(k * v for k, v in d.items()) == D.expected_distinct()
    var = sum(k * k * v for k, v in d.items()) - D.expected_distinct() ** 2
    assert var == D.variance_distinct()
