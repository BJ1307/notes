import sys
from itertools import permutations as itp
from math import e, factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import perms as P  # noqa: E402
import perms_exam as E  # noqa: E402
import perms_unique as U  # noqa: E402


def test_basic():
    for n in range(7):
        assert sorted(E.permutations(list(range(n)))) == sorted(map(list, itp(range(n))))
    assert E.permutations([1, 2, 3]) == [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]]


def test_unique_all_methods():
    for nums in ([1, 1, 2], [1, 1, 2, 2, 3], [3, 1, 3, 1], [5, 5, 5], [2, 0, 2, 1, 0]):
        truth = sorted(set(itp(nums)))
        for method in (U.unique_permutations, P.sort_skip, P.all_by_next):
            got = method(list(nums))
            assert sorted(map(tuple, got)) == truth and len(got) == len(truth)
        assert P.count_unique(nums) == len(truth)


def test_tree_nodes():
    assert P.tree_nodes(3) == 16 and P.tree_nodes_unique([1, 1, 2]) == 9
    for n in range(1, 10):
        assert P.tree_nodes(n) < e * factorial(n)
