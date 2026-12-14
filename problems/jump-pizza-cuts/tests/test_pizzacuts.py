import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import pizzacuts as P  # noqa: E402


def test_closed_form():
    for n in range(1, 30):
        assert P.expected_exact(n) == Fraction((n + 2) * (n + 3), 6)
    assert P.expected_exact(1) == 2 and P.expected_exact(2) == Fraction(10, 3)


def test_formula_matches_raster_without_overcount():
    same, over, fine_ok, nbad = P.raster_agreement(4, trials=15, m=600, m_fine=2000)
    assert over == 0 and same >= 0.7


def test_monte_carlo_both_models():
    m, se = P.mc_expected(5, "A", 40_000)
    assert abs(m - float(P.expected_exact(5))) < 4 * se
    m, se = P.mc_expected(5, "B", 4_000)
    assert abs(m - float(P.expected_exact(5, Fraction(1, 2)))) < 4 * se


def test_vectorized_count_matches_scalar():
    rng = np.random.default_rng(0)
    E = np.stack([P.chords_endpoints(6, rng) for _ in range(50)])
    assert (P.count_crossings_batch(E) == np.array([P.n_intersections(e) for e in E])).all()
