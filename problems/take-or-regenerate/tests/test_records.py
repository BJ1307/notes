import sys
from math import e
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import records as R  # noqa: E402


def test_closed_forms_and_series():
    cf = R.closed_forms()
    assert abs(sum(R.p_more_than(n) for n in range(30)) - e) < 1e-12
    assert abs(sum(n * R.p_equal(n) for n in range(2, 40)) - e) < 1e-12
    assert abs(sum(n * n * R.p_equal(n) for n in range(2, 40)) - 3 * e) < 1e-12
    assert abs(R.cdf_max(1) - 1) < 1e-12 and abs(R.cdf_max(0.5) - cf["P(M<=1/2)"]) < 1e-12
    assert 0.76 < R.median_max() < 0.77


def test_simulation():
    cf, sim = R.closed_forms(), R.simulate(60_000, seed=3)
    for k, tol in (("E[N]", 0.02), ("Var[N]", 0.03), ("E[M]", 0.006), ("P(M<=1/2)", 0.01), ("E[L]", 0.006), ("E[S]", 0.015)):
        assert abs(sim[k] - cf[k]) < tol, k
