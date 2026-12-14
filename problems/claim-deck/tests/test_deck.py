import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import deck as D  # noqa: E402


def test_values():
    assert D.value(D.proportional()) == 15 == D.upper_bound()
    assert D.best_with_size(15) == (F(15), {1: 1, 2: 2, 3: 3, 4: 4, 5: 5})
    assert D.best_with_size(16)[0] == F(40, 3) and D.best_with_size(5)[0] == 10
    assert D.value({k: 1 for k in range(1, 6)}) == 5


def test_followups_removal_and_free_last():
    assert abs(D.removal_value((1, 3, 5, 7, 9)) - 13) < 1e-9
    assert abs(D.removal_value((0, 1, 2, 3, 4)) - 10) < 1e-9 and abs(D.removal_value((1, 2, 3, 4, 5)) - 8) < 1e-9
    assert D.best_removal(10) == ((0, 1, 2, 3, 4), 10.0)
    assert D.best_removal(25)[0] == (1, 3, 5, 7, 9) and abs(D.best_removal(25)[1] - 13) < 1e-9
    assert all(abs(D.static_removal_cost((1, 3, 5, 7, 9), k) - 13) < 1e-12 for k in range(1, 6))
    C, p = D.free_last_constant()
    assert abs(C - 11.4423) < 1e-3 and abs(sum(p) - 1) < 1e-12
    assert all(abs(k * (1 / p[k - 1] - 1) - C) < 1e-9 for k in range(1, 6))


def test_extensions():
    assert D.general_value(lambda k: k * k)[1] == 55 and D.general_value(lambda k: k, 10)[1] == 55
    for n in (3, 6, 9, 15):
        v, comp = D.best_reverse(n)
        assert v == 3 and comp == (2 * n // 3, n // 3, 0, 0, 0)
