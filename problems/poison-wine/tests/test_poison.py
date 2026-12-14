import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import poison as P  # noqa: E402


def test_binary():
    assert P.check_all(1000, 10) and P.check_all(1024, 10)
    assert P.plan(1000)[600] == [3, 4, 6, 9]
    assert P.max_bottles(10, 1) == 1024 and P.max_bottles(10, 2) == 59049


def test_two_poison_and_deaths():
    assert not P.pairs_distinguishable([1, 2, 3])
    assert P.pairs_distinguishable([0, 1, 2, 4])
    assert [P.exact_two_poison_max(t) for t in (3, 4, 5)] == [4, 5, 6]
    g = P.greedy_two_poison(10, 30)
    assert len(g) >= 16 and P.pairs_distinguishable(g)
    assert P.min_worst_deaths(1000, 10) == 8
    assert max(bin(b).count("1") for b in range(1000)) == 9
