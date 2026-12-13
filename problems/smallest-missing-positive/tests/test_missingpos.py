import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import missingpos as M  # noqa: E402
import missingpos_exam as E  # noqa: E402

EDGE = [[], [-3, -1, 0], [2, 3, 4], [1, 1, 1], [1, 2, 3], [-5, 0, 1, 1, 2, 2, 3], [1, 10 ** 18], [1, 1, 3],
        [0, 0, 2, 2], [1], [2], [-1, 1, 2, 2, 2, 4]]


def test_edge_cases():
    for a in EDGE:
        want = M.brute(a)
        assert E.first_missing_scan(a) == want
        assert E.first_missing_skip(a) == want
        assert M.first_missing_gallop(a) == want


def test_random_with_duplicates():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        n = int(rng.integers(0, 40))
        a = sorted(int(x) for x in rng.integers(-5, 25, size=n))
        want = M.brute(a)
        assert E.first_missing_scan(a) == want == E.first_missing_skip(a) == M.first_missing_gallop(a)
        d = sorted(set(a))
        assert E.first_missing_distinct(d) == M.brute(d)


def test_distinct_version_fails_with_duplicates():
    assert E.first_missing_distinct([1, 1, 2]) == 2 and M.brute([1, 1, 2]) == 3


def test_adversary_instances_and_reads():
    t = 50
    b = M.adversary_base(t)
    assert M.brute(b) == t + 1
    for j in range(1, t + 1):
        v = M.adversary_variant(t, j)
        assert v == sorted(v) and M.brute(v) == j
        assert sum(x != y for x, y in zip(b, v)) == 2
    ans, r = M.reads(E.first_missing_scan, b)
    assert ans == t + 1 and r >= t
    rng = np.random.default_rng(1)
    big = M.random_sorted(100000, rng, dup=1000)
    a1, r1 = M.reads(E.first_missing_scan, big)
    a2, r2 = M.reads(E.first_missing_skip, big)
    a3, r3 = M.reads(M.first_missing_gallop, big)
    assert a1 == a2 == a3 and r2 < r1 / 10
    few = M.random_sorted(100000, rng, dup=2)
    b1, s1 = M.reads(E.first_missing_scan, few)
    b2, s2 = M.reads(E.first_missing_skip, few)
    b3, s3 = M.reads(M.first_missing_gallop, few)
    assert b1 == b2 == b3 and s2 > s1 and s3 < s2
