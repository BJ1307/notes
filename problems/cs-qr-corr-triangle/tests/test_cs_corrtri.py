import sys
from pathlib import Path
import numpy as np
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_corrtri as T


def test_bounds():
    lo, hi = T.bounds(0.9, 0.9)
    assert abs(lo - 0.62) < 1e-12 and abs(hi - 1) < 1e-12
    for a, b in [(0.3, 0.7), (0.8, -0.2)]:
        lo, hi = T.bounds(a, b)
        assert abs(T.det3(a, b, lo)) < 1e-12 and abs(T.det3(a, b, hi)) < 1e-12
        slo, shi = T.feasible_scan(a, b)
        assert abs(slo - lo) < 3e-3 and abs(shi - hi) < 3e-3


def test_construct_and_slopes():
    x, y, w = T.construct(0.8, 0.6, -1.0)
    assert abs(np.corrcoef(x, w)[0, 1] - 0.0) < 0.01
    a, b, r = T.slopes(x, y)
    assert abs(a * b - r * r) < 1e-12


def test_hedge_via_intermediary_and_tls_between():
    import numpy as np
    for rr, want in ((-1.0, 1 - 0.62 ** 2), (0.0, 1 - 0.81 ** 2), (1.0, 0.0)):
        x, y, w = T.construct(0.9, 0.9, rr)
        c = np.corrcoef(x, w)[0, 1]
        assert 1 - c * c == pytest.approx(want, abs=0.01)
    rng = np.random.default_rng(3)
    for _ in range(50):
        x = rng.standard_normal(500); y = rng.normal(0, 1) * x + rng.standard_normal(500) * rng.uniform(0.2, 3)
        C = np.cov(x, y); sxx, syy, sxy = C[0, 0], C[1, 1], C[0, 1]
        ev = np.linalg.eigh(C)[1][:, -1]; m = ev[1] / ev[0]
        lo, hi = sorted((sxy / sxx, syy / sxy))
        assert lo <= m <= hi
