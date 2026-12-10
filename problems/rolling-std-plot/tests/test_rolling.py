"""第 46 题：模拟市场的性质、滚动回归的现象、几种改进；C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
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


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "rolling.cpp")
    months = cpprun.run(exe, "months\n").splitlines()
    py = R.rolling()
    assert len(months) == len(py)
    for line, row in zip(months, py):
        v = line.split()
        assert int(v[1]) == row[0] and abs(float(v[3]) - row[1]) < 1e-6 and abs(float(v[5]) - row[2]) < 1e-6
    var = {ln.split()[0]: ln.split() for ln in cpprun.run(exe, "variants\n").splitlines()}
    assert abs(float(var["raw_1y"][4]) - R.pooled()["slope"]) < 1e-3
    assert abs(float(var["volnorm_ridge_4y"][6]) - R.pooled(R.P(train=1008), "volnorm", 2.0)["oos_r2"]) < 1e-4
