import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import bishops as B  # noqa: E402


def test_brute_force_small():
    for n in range(2, 8):
        assert B.brute_force(n) == (2 * n - 2, 2 ** n)
    assert B.brute_force(1) == (1, 1)


def test_construction():
    for n in range(1, 60):
        c = B.construction(n)
        assert B.non_attacking(c) and len(c) == (2 * n - 2 if n > 1 else 1)
