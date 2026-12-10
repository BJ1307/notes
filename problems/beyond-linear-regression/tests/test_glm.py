import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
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


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "glm.cpp"))
    cases = [("logistic 5000 1", G.logistic(*G.data_fill(5000, 1))), ("poisson 5000 2", G.poisson(*G.data_counts(5000, 2))),
             ("huber 2000 3", G.huber(*G.data_heavy(2000, 3))), ("quantile 5000 4 0.9", G.quantile(*G.data_hetero(5000, 4), 0.9))]
    for cmd, ref in cases:
        out = cpprun.run(exe, cmd + "\n").split()
        assert np.allclose([float(out[2]), float(out[4])], ref, atol=1e-6)
