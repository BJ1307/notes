import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import nondecr as N  # noqa: E402


def test_counts():
    assert N.count_nondecreasing() == 3003 == N.dp_count()
    assert N.p_nondecreasing(2) == F(7, 12)
    for n in range(1, 6):
        assert N.brute(n) == N.p_nondecreasing(n)


def test_variants():
    assert N.p_strict() == 0 and N.p_strict(3) == F(20, 216)
    assert N.p_monotone_either() == F(6000, 6 ** 10)
    assert N.p_nondecreasing(10) / N.p_nondecreasing(9) == F(1, 4)
