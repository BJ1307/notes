import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import arima as A  # noqa: E402


def test_acf_pacf_lb_match_statsmodels():
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import acf, pacf
    rng = np.random.default_rng(0)
    y = A.arma(rng, 800, (0.7,), (-0.4,))
    assert np.abs(acf(y, nlags=10, fft=False) - A.acf(y, 10)).max() < 1e-12
    assert np.abs(pacf(y, nlags=10, method="ldb") - A.pacf(y, 10)).max() < 1e-12
    q, _ = A.ljung_box(y, 10)
    assert abs(q - float(acorr_ljungbox(y, lags=[10])["lb_stat"].iloc[0])) < 1e-8
    I = A.identification()
    assert abs(I["AR(1)，φ = 0.7"][1][2] - 0.49) < 0.06 and abs(I["MA(1)，θ = 0.7"][1][2]) < 0.06


def test_violations():
    U = A.unit_root(2000)
    assert U["rej_normal"] > 0.3 and abs(U["rej_df"] - 0.05) < 0.02
    od = A.over_difference()
    assert od["acf_d"][1] < -0.2 and od["theta_hat"] < -0.9 and od["mse_diff"] > od["mse_level"]
    G = A.garch_experiment()
    assert G["lb_res"][1] > 0.05 and G["lb_sq"][1] < 1e-6 and G["cov_terc"][2] < 0.93 < G["cov_terc"][0]
    ft = A.fat_tails()
    assert ft[0.95] > 0.95 and ft[0.99] < 0.985
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ls = A.level_shift(60)
    assert ls["均值中途跳 5"][0] > 0.8 and ls["没有跳"][0] < 0.1
    bf = A.break_forecast()
    assert bf["mse_roll"] < bf["mse_exp"]


def test_extensions():
    r = A.roll_spread(n=50000)
    assert abs(r["s_hat"] - r["s"]) < 0.01 and -0.5 < r["rho1"] < -0.4
    g = A.garch_interval_fix()
    assert g["常数宽度"][2] < 0.92 < g["EWMA 估计的 σ̂ₜ（λ = 0.94）"][2]
