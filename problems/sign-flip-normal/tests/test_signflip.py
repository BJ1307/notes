import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import signflip as S  # noqa: E402


def test_estimators():
    X, Y = S.simulate(20000, beta=1.5, seed=1)
    assert abs(S.ols_slope(X, Y)) < 0.05
    b, s2 = S.square_regression(X, Y)
    assert abs(b - 1.5) < 0.05 and abs(s2 - 0.25) < 0.1
    be, se = S.em(X, Y)
    assert abs(abs(be) - 1.5) < 0.02 and abs(se - 0.5) < 0.02
    assert S.fourth_cumulant_W(0.0) == 0 and abs(S.fourth_cumulant_W(2.0) + 32) < 1e-12
    X, Y = S.simulate(400000, beta=1.5, mu=1.0, seed=2)                 # 样本四阶累积量约 −2β⁴μ⁴ = −10.1
    Yc = Y - Y.mean()
    k4 = (Yc ** 4).mean() - 3 * (Yc ** 2).mean() ** 2
    assert abs(k4 + 2 * 1.5 ** 4) < 0.6


def test_extensions():
    X, Y = S.simulate_p(200000, 1.5, 0.7, seed=2)
    b1, b2, d = S.identify_p(X, Y)
    assert abs(b1 - 0.6) < 0.02 and abs(b2 - 1.5) < 0.02 and abs(d - 0.4) < 0.02
    X, Y = S.simulate_p(200000, -1.5, 0.3, seed=2)                     # 和 (1.5, 0.7) 分不开
    c1, c2, _ = S.identify_p(X, Y)
    assert abs(c1 - b1) < 0.03 and abs(c2 - b2) < 0.03
    for beta, se in ((1.5, 0.5), (1.0, 1.0)):
        X, Y = S.simulate(200000, beta=beta, se=se, seed=4)
        assert abs(np.corrcoef(X ** 2, Y ** 2)[0, 1] - S.corr_squares(beta, 1.0, se)) < 0.01
