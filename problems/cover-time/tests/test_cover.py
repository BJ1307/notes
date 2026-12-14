import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import cover as C  # noqa: E402


def test_formulas():
    assert [C.complete_cover_return(n) for n in (2, 3, 4)] == [2, 5, F(17, 2)]
    assert C.cycle_cover(3) == 3 and C.cycle_cover(6) == 15
    assert abs(C.sim_complete(5, 40000, 1) - 37 / 3) < 0.15
    t, last = C.sim_cycle(6, 40000, 1)
    assert abs(t - 15) < 0.3 and last[0] == 0 and all(abs(x - 0.2) < 0.015 for x in last[1:])


def test_exact_chain():
    for n in (3, 4, 6, 9):
        e, last = C.cycle_exact(n)
        assert abs(e - n * (n - 1) / 2) < 1e-9
        assert abs(last[0]) < 1e-12 and all(abs(p - 1 / (n - 1)) < 1e-12 for p in last[1:])
    assert C.cycle_cover_return(3) == 5 == C.complete_cover_return(3)
    assert C.complete_half(4) == 1
