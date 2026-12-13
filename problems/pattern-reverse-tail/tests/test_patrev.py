import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import patrev as R  # noqa: E402


def pats(L):
    return ["".join(t) for t in product("HT", repeat=L)]


def test_counts_match_brute():
    for w in ("HH", "HT", "HHT", "HTH", "HHTH"):
        assert R.avoid_counts(w, 11) == [R.avoid_count_brute(w, m) for m in range(12)]


def test_reverse_same_distribution():
    for L in range(1, 7):
        for w in pats(L):
            assert R.survival(w, 18) == R.survival(w[::-1], 18)
    assert R.survival("HHTH", 16) == R.survival("HTTH", 16)
    assert R.survival("HHT", 8) != R.survival("HTH", 8)


def test_tail_sum():
    assert abs(R.tail_sum_expectation("HT") - 4) < 1e-9
    assert abs(R.tail_sum_expectation("HH") - 6) < 1e-9
    assert abs(R.tail_sum_expectation("HTH") - 10) < 1e-9
    assert R.avoid_counts("HT", 6) == [1, 2, 3, 4, 5, 6, 7]
    assert abs(R.race("HHT", "THH") - 0.25) < 1e-9
