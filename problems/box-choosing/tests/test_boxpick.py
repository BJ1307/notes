import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import boxpick as B  # noqa: E402


def test_parts():
    c, p = B.part1()
    assert abs(c - 0.33209) < 1e-4 and abs(sum(p) - 1) < 1e-9 and all(abs(p[k] - (k + 1) / 15) < 0.004 for k in range(5))
    assert B.part2_values() == (F(13, 3), F(19, 5))
    assert B.part3_fluid() == (21, 15, 9)
    c4, lo, _ = B.part4()
    assert abs(c4 - 67.463) < 1e-2 and lo == 75 and B.part4_oneshot()[1] == 74
    s5, s2 = B.simulate_part3(5, 3000), B.simulate_part3(2, 2000)
    assert abs(s5 - 3) < 0.15 and abs(s2 - 2) < 1e-9


def test_extensions():
    c5, p5 = B.part1(5)
    assert p5[0] == 0 and p5[1] == 0 and abs(sum(p5) - 1) < 1e-9
    c200, p200 = B.part1(200)
    assert all(abs(p200[k] - (k + 1) / 15) < 1e-3 for k in range(5))
    assert [B.greedy_is_equilibrium(b) for b in (12, 14, 15, 16, 20)] == [False, False, True, True, True]
    for b in range(15, 23):
        assert B.greedy_values(b)[0][2] == 3 + F(b, 15)
    assert B.part4_bounds() == (71, 82)
