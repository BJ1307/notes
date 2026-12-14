import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import majority as M  # noqa: E402
from majority_exam import majority_bits, majority_checked, majority_element, over_third  # noqa: E402


def test_against_brute_force():
    assert all(v == 0 for v in M.compare(trials=1500, seed=3).values())


def test_examples():
    assert majority_element([2, 2, 1, 1, 1, 2, 2]) == 2
    assert majority_checked([1, 2, 3]) is None and majority_checked([]) is None
    assert majority_bits([-3, -3, 5]) == -3
    assert sorted(over_third([1, 2, 1, 2, 3, 1, 2])) == [1, 2]
    assert over_third([1, 2, 3]) == []


def test_segments_balance():
    for t, (a, b, c, x, y) in enumerate(M.segments([2, 2, 1, 1, 1, 2, 2])[:-1]):
        assert x == y
