"""第 7 题的关键数字和结论。运行：pytest problems/two-assets/tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import twoasset as t  # noqa: E402

WS = np.linspace(0, 1, 200001)


def test_min_variance_matches_grid():
    assert np.isclose(t.minvar_weight(), 0.8)
    assert abs(WS[np.argmin(t.port(WS)["var"])] - 0.8) < 1e-4
    assert np.isclose(t.port(0.8)["var"], 0.008)


def test_general_formula_any_correlation():
    ws = np.linspace(-3, 3, 600001)
    for rho in [-0.9, -0.3, 0.0, 0.4, 0.8]:
        assert abs(ws[np.argmin(t.port(ws, rho)["var"])] - t.minvar_weight(rho=rho)) < 1e-4


def test_risk_contributions_sum_and_equalize():
    for rho in [0.0, 0.5, -0.4]:
        rc = t.risk_contrib(2 / 3, rho)
        assert np.isclose(rc.sum(), t.port(2 / 3, rho)["var"])        # 两项贡献相加 = 组合方差
        assert np.isclose(rc[0], rc[1])                               # 两项资产：和相关系数无关


def test_max_sharpe():
    w, z = t.tangency_two()
    assert np.isclose(w, 8 / 11) and np.allclose(z, [4, 1.5])
    assert abs(WS[np.argmax(t.sharpe(WS))] - 8 / 11) < 1e-4
    assert np.isclose(t.sharpe(8 / 11), 0.5)


def test_equal_variances():
    assert np.isclose(t.minvar_weight(0.2, 0.2, 0.3), 0.5)
    assert np.isclose(t.tangency_two(0.0, s_a=0.2, s_b=0.2)[0], 0.4)  # 超额收益不同：不等权


def test_short_constraint_binds_when_rho_exceeds_vol_ratio():
    assert np.isclose(t.minvar_weight(rho=0.8), 4 / 3)
    assert t.minvar_weight(rho=0.8, lo=0, hi=1) == 1
    assert t.minvar_weight(rho=0.49) < 1 < t.minvar_weight(rho=0.51)  # 临界点 ρ = σ_A/σ_B = 0.5


def test_perfect_negative_correlation_zero_variance():
    assert np.isclose(t.port(2 / 3, -1.0)["var"], 0)
