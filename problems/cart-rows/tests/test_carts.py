import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import carts as C  # noqa: E402


def test_formulas():
    assert C.expected_time(10, 10) == 100 and C.expected_time(10, 10, True) == 200
    assert C.expected_time(3, 7) == 21 and C.expected_time(1, 1) == 1 and C.expected_time(2, 2) == 4
    for A, B in ((4, 9), (6, 6), (1, 12)):
        assert C.expected_time(A, B) == A * B and C.expected_time(A, B, True) == 2 * A * B


def test_ehrenfest_and_simulation():
    assert C.ehrenfest_time(20, 10) == F(35008504, 63)
    assert abs(C.simulate(10, 10, False, 20000, 1) - 100) < 4
    assert abs(C.simulate(10, 10, True, 20000, 1) - 200) < 8


def test_momentary():
    assert C.momentary_time(10, 10) == 181 and C.momentary_time(2, 2) == 5 and C.momentary_time(1, 1) == 1
    for A, B in ((3, 7), (4, 9)):
        assert C.momentary_time(A, B) == 2 * A * B - (A + B - 1)
