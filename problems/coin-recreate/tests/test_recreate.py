import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import recreate as RC  # noqa: E402


def test_values():
    assert abs(float(RC.p_exact_sequence()) - 2.1381e-13) < 1e-16
    assert RC.euclid_steps(30, 70) == 4 and RC.flips_min_strategy(30, 70) == F(47, 16)
    assert RC.flips_min_strategy(50, 50) == 2 and RC.flips_min_strategy(40, 60) == F(11, 4)
    assert all(RC.flips_dp(h, 100 - h) == RC.flips_min_strategy(h, 100 - h) for h in range(1, 100))
    assert abs(float(RC.average_flips()) - 2.9114) < 1e-3


def test_biased_transfer_matrix():
    for N in (1, 2, 5, 8):
        for p in (F(1, 2), F(3, 5), F(9, 10)):
            assert RC.p_exact_biased(N, p) == RC.p_exact_brute(N, p)
    assert RC.p_exact_biased(100, F(1, 2)) == RC.p_exact_sequence(100)
    assert RC.p_exact_brute(2, F(1, 2)) == F(3, 8)
