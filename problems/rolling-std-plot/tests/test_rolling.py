"""第 46 题：模拟市场的性质、滚动回归的现象、几种改进。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import rolling as R  # noqa: E402


def test_market_and_ewma_use_only_past():
    sigma, f, y, X = R.market()
    assert abs(f.std() - 1) < 0.15 and sigma[1300:1360].mean() > 2.5 * sigma[1000:1290].mean()
    v = R.ewma_vol(y)
    y2 = y.copy(); y2[1500] = 10.0
    assert np.array_equal(R.ewma_vol(y2)[:1501], v[:1501])          # 第 1500 天的波动估计不用当天的收益


def test_phenomena():
    rows = R.rolling()
    s = R.summary(rows)
    assert s["sy_max"] / s["sy_min"] > 5 and s["sp_max"] / s["sp_min"] > 5
    assert s["ratio_med"] < 0.3 and s["ratio_med"] > 1.5 * s["oracle_ratio_med"]
    c = []
    R.rolling(coefs=c)
    c = np.array(c); starts = np.array([r[0] for r in rows])
    before = c[(starts > 1000) & (starts < 1290), 2].mean()
    during = c[(starts > 1400) & (starts < 1540), 2].mean()
    assert during > before + 0.001                                  # 危机进入训练窗口后，滞后收益的系数被带偏（单位：收益）


def test_fixes_improve_calibration():
    raw = R.pooled()
    fixed = R.pooled(R.P(train=1008), mode="volnorm", ridge=2.0)
    assert raw["slope"] < 0.4 and raw["oos_r2"] < 0
    assert 0.7 < fixed["slope"] < 1.5 and fixed["oos_r2"] > 0


def test_scaling_by_calibration_slope_is_optimal():
    yy, pp = R.pooled_series()
    s = R.pooled()["slope"]
    mse = lambda k: float(((yy - yy.mean() - k * (pp - pp.mean())) ** 2).mean())
    assert mse(s) < mse(s * 0.9) and mse(s) < mse(s * 1.1) and mse(s) < mse(1.0)
