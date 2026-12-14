import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import stairs as ST  # noqa: E402


def test_counts():
    for n in range(1, 16):
        assert ST.any_steps(n) == ST.count(n, range(1, n + 1))
        assert ST.even_steps(n) == ST.count(n, range(2, n + 1, 2))
        assert ST.one_two(n) == ST.count(n, [1, 2])
    assert (ST.any_steps(10), ST.even_steps(10), ST.one_two(10)) == (512, 16, 89)


def test_variants_by_enumeration():
    from math import comb
    for n in range(1, 12):
        walks = ST.compositions(n, [1, 2])
        assert len(walks) == ST.one_two(n)
        ok = [w for w in walks if not any(a == 2 and b == 2 for a, b in zip(w, w[1:]))]
        assert len(ok) == ST.no_two_twos(n)
        assert ST.count(n, [1, 2, 3]) == len(ST.compositions(n, [1, 2, 3]))
        assert ST.count(n, range(1, n + 1, 2)) == len(ST.compositions(n, range(1, n + 1, 2)))
        assert sum(comb(n - k, k) for k in range(n // 2 + 1)) == ST.one_two(n)
        assert sum(ST.by_moves(n).values()) == ST.any_steps(n)
    assert [ST.count(n, [1, 2, 3]) for n in range(1, 6)] == [1, 2, 4, 7, 13]
    assert [ST.no_two_twos(n) for n in range(1, 7)] == [1, 2, 3, 4, 6, 9]
