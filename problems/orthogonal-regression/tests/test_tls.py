import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import tls as T  # noqa: E402


def test_tls_minimizes_perpendicular_and_matches_pca():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    y = 0.7 * x + rng.normal(size=300) * 0.5
    b = T.tls(x, y)
    assert abs(b - T.deming(x, y, 1.0)) < 1e-10
    for db in (-0.05, 0.05, 0.2):
        assert T.perp_ss(x, y, b) < T.perp_ss(x, y, b + db)
    pc = np.linalg.svd(np.c_[x - x.mean(), y - y.mean()], full_matrices=False)[2][0]
    assert abs(pc[1] / pc[0] - b) < 1e-10
    # 三个斜率的顺序：OLS ≤ TLS ≤ 反向（正相关时）
    assert T.ols_slope(x, y) <= b <= T.reverse_slope(x, y)
    # TLS 对称：把 x、y 对调，斜率取倒数
    assert abs(T.tls(y, x) - 1 / b) < 1e-10


def test_errors_in_variables():
    for s, ols, rev, tl, dem in T.slope_vs_noise([0.3, 0.7, 1.0]):
        assert abs(ols - 2 / (1 + s * s)) < 0.05          # 衰减系数 = 信度
        assert ols < 2 < rev and abs(dem - 2) < 0.06
    res = T.prediction_mse()
    assert res["OLS"][1] < res["TLS"][1] and res["OLS"][1] < res["Deming"][1]
    a, b = T.hedge_example()
    hs = {k: T.hedged_var(a, b, h) for k, h in [("ols", 1 / T.reverse_slope(a, b)), ("tls", 1 / T.tls(a, b)), ("dem", 1 / T.deming(a, b, 2.25))]}
    assert hs["ols"] == min(hs.values())


def test_iv_and_multi():
    ols, iv, rel, var_u = T.iv_two_measurements()
    assert abs(ols - 2 / 1.49) < 0.05 and abs(iv - 2) < 0.05
    assert abs(rel - 1 / 1.49) < 0.02 and abs(var_u - 0.49) < 0.02
    o, t = T.multi_example()
    assert np.allclose(o, 0.8 * np.array([1, -0.5, 2]), atol=0.05)
    assert np.allclose(t, [1, -0.5, 2], atol=0.06)
    # 四个点的例子
    x, y = np.array([0, 1, 2, 3.]), np.array([0, 1, 3, 3.])
    assert abs(T.tls(x, y) - 1.1716667914) < 1e-9 and abs(T.tls_multi(x[:, None], y)[0] - T.tls(x, y)) < 1e-12
