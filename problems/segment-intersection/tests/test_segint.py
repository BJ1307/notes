import sys
from fractions import Fraction as Fr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import segint as S  # noqa: E402
import segint_exam as E  # noqa: E402


def test_named_cases():
    for name, a, b, c, d, exp in S.CASES:
        assert E.intersect(a, b, c, d) == exp == S.reference(a, b, c, d), name
        # 交换两条线段、交换端点顺序，结果不变
        assert E.intersect(c, d, a, b) == exp and E.intersect(b, a, d, c) == exp, name


def test_exhaustive_grid():
    total, bad, hit, col, touch = S.exhaustive(3)
    assert total == 6561 and bad == 0 and col > 1000 and touch > 1000


def test_random_and_points():
    assert S.random_check(trials=5000) == 0
    assert S.intersection((0, 0), (4, 4), (0, 4), (4, 0)) == (2, 2)
    assert S.intersection((0, 0), (3, 0), (2, 0), (5, 0)) == ((2, 0), (3, 0))
    assert S.intersection((0, 0), (1, 1), (2, 2), (3, 3)) is None


def test_float_trouble():
    fc, fres, ec, eres = S.float_trouble()
    assert fc != 0 and fres is False and ec == 0 and eres is True
    assert E.intersect((Fr(0), Fr(0)), (Fr(1, 3), Fr(1, 3)), (Fr(1, 3), Fr(1, 3)), (Fr(1), Fr(0)))
