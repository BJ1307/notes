import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import glm as G  # noqa: E402


def test_against_statsmodels():
    X, y = G.data_fill(5000, 1)
    assert np.allclose(G.logistic(X, y), sm.Logit(y, X).fit(disp=0).params, atol=1e-8)
    X, y = G.data_counts(5000, 2)
    assert np.allclose(G.poisson(X, y), sm.GLM(y, X, family=sm.families.Poisson()).fit().params, atol=1e-8)
    X, y = G.data_heavy(2000, 3)
    assert np.allclose(G.huber(X, y), sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit().params, atol=1e-3)
    X, y = G.data_hetero(5000, 4)
    for tau in (0.1, 0.5, 0.9):
        ref = sm.QuantReg(y, X).fit(q=tau).params
        b = G.quantile(X, y, tau)
        assert G.check_loss(y - X @ b, tau) <= G.check_loss(y - X @ ref, tau) + 1e-4


def test_extensions():
    sd, se_p, se_q, se_r = G.overdispersion(2000, 60, 1)
    assert se_p < sd / 2 and abs(se_r / sd - 1) < 0.3
    b0, b1 = G.exposure_demo(20000, 2)
    assert abs(b0[1] - 0.8) > 0.15 and abs(b1[1] - 0.8) < 0.03
    path = G.separable_path()
    assert all(b2 > b1 for (b1, _), (b2, _) in zip(path, path[1:])) and path[-1][1] > -0.01
