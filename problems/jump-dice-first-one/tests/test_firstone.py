import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import firstone as D  # noqa: E402


def test_exact():
    e_unc, p, e_cond = D.exact_tables()
    assert abs(e_unc - 6) < 1e-12 and abs(p - 0.5) < 1e-12 and abs(e_cond - 3) < 1e-12
    assert D.general(6, 1) == 3 and D.general(6, 3) == Fraction(3, 2)


def test_brute_simulation():
    o = D.simulate_brute(n=40_000, seed=7)
    assert abs(o["e_cond"] - 3) < 4 * (6 / o["n_keep"]) ** 0.5
    assert abs(o["e_unc"] - 6) < 4 * (30 / 40_000) ** 0.5
