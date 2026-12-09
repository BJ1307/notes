"""第 9 题：手写 OLS 和检验与 statsmodels 对拍，以及关键结论。运行：pytest problems/interaction-attenuation/tests"""
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import reg9 as r  # noqa: E402


def _data():
    return r.interaction_data(1000, np.random.default_rng(0))


def test_hand_ols_matches_statsmodels():
    X, D, Y = _data()
    fit = r.ols(Y, X, D, X * D)
    sm_fit = sm.OLS(Y, sm.add_constant(np.column_stack([X, D, X * D]))).fit()
    assert np.allclose(fit["beta"], sm_fit.params) and np.allclose(fit["cov"], sm_fit.cov_params())


def test_lincomb_and_joint_tests_match_statsmodels():
    X, D, Y = _data()
    fit = r.ols(Y, X, D, X * D)
    sm_fit = sm.OLS(Y, sm.add_constant(np.column_stack([X, D, X * D]))).fit()
    t_mine = r.lincomb_test(fit, [0, 1, 0, 1])
    t_sm = sm_fit.t_test([0, 1, 0, 1])
    assert np.isclose(t_mine["t"], float(np.squeeze(t_sm.tvalue)))
    F_mine = r.joint_test(fit, [[0, 1, 0, 0], [0, 0, 0, 1]])
    F_sm = sm_fit.f_test([[0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.isclose(F_mine["F"], float(np.squeeze(F_sm.fvalue)))


def test_group_slope_reparametrization():
    X, D, Y = _data()
    fit = r.ols(Y, X, D, X * D)
    alt = r.ols(Y, X * (1 - D), D, X * D)                             # 第三列的系数直接是第 1 组斜率
    t = r.lincomb_test(fit, [0, 1, 0, 1])
    assert np.isclose(alt["beta"][3], t["est"]) and np.isclose(np.sqrt(alt["cov"][3, 3]), t["se"])


def test_covariance_between_b1_b3_is_negative():
    X, D, Y = _data()
    fit = r.ols(Y, X, D, X * D)
    assert fit["cov"][1, 3] < 0


def test_significance_mechanisms():
    rng = np.random.default_rng(4)
    X1, X2, Y = r.two_signal_data(500, rng, "proxy")
    single = r.coef_table(r.ols(Y, X2))[1]; multi = r.coef_table(r.ols(Y, X1, X2))[2]
    assert single[4] < 0.01 and multi[4] > 0.1 and abs(multi[1]) < abs(single[1]) / 3   # 系数本身变小
    X1, X2, Y = r.two_signal_data(500, rng, "collinear")
    single = r.coef_table(r.ols(Y, X2))[1]; fit = r.ols(Y, X1, X2); multi = r.coef_table(fit)[2]
    assert multi[2] > 5 * single[2] and multi[4] > 0.1                                  # 标准误暴涨
    assert r.joint_test(fit, [[0, 1, 0], [0, 0, 1]])["p"] < 1e-6                         # 联合检验仍显著
    X1, X2, Y = r.two_signal_data(500, rng, "suppressor")
    assert r.coef_table(r.ols(Y, X1))[1][4] > 0.05 and r.coef_table(r.ols(Y, X1, X2))[1][4] < 1e-3


def test_attenuation_and_noise_in_y():
    rng = np.random.default_rng(1)
    _, Xo, Y = r.measurement_error_data(400_000, rng)
    assert abs(r.ols(Y, Xo)["beta"][1] - 1.5) < 0.01
    _, Xo, Y = r.measurement_error_data(400_000, rng, k=2)
    assert abs(r.ols(Y, Xo)["beta"][1] - 12 / 7) < 0.01
    Xs, _, Y = r.measurement_error_data(400_000, rng, var_v=3.0)
    assert abs(r.ols(Y, Xs)["beta"][1] - 2.0) < 0.01


def test_cov_b1_b3_equals_minus_var_b1():
    X, D, Y = _data()
    fit = r.ols(Y, X, D, X * D)
    assert np.isclose(fit["cov"][1, 3], -fit["cov"][1, 1])
