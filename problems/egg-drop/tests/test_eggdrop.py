import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import egg_exam as E  # noqa: E402
import eggdrop as D  # noqa: E402


def test_recursion_matches_binomial_and_dp():
    assert all(E.floors_covered(d, k) == D.covered_binomial(d, k) for d in range(30) for k in range(1, 8))
    assert all(E.min_drops(k, n) == D.worst_case_dp(k, n) for k in range(1, 4) for n in range(0, 45))


def test_cases_100_floors():
    assert [E.min_drops(k, 100) for k in (1, 2, 3, 4, 7, 20)] == [100, 14, 9, 8, 7, 7]
    assert E.min_drops(50, 100) == math.ceil(math.log2(101))
    d, floors = D.two_egg_plan(100)
    assert d == 14 and floors[:4] == [14, 27, 39, 50] and floors[-1] == 100


def test_strategy_finds_answer_within_bound():
    for k in (1, 2, 3, 4):
        res = [D.play(k, 100, c) for c in range(101)]
        assert all(found == c for (used, found), c in zip(res, range(101)))
        assert max(used for used, _ in res) == E.min_drops(k, 100)
