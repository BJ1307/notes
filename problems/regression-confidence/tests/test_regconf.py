"""第 45 题：OLS 与标准误、t 与 r 的关系、重叠收益、检验力、学习曲线、最优窗口；C++ 与 Python 一致。"""
import sys
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import regconf as R  # noqa: E402


def test_ols_against_numpy_and_t_from_r():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300); y = 0.3 * x + rng.standard_normal(300)
    o = R.ols1(x, y)
    b, a = np.polyfit(x, y, 1)
    assert abs(o["b"] - b) < 1e-12 and abs(o["a"] - a) < 1e-12
    r = np.corrcoef(x, y)[0, 1]
    assert abs(o["t"] - R.t_from_r(r, 300)) < 1e-9 and abs(o["r2"] - r * r) < 1e-12
    assert abs(R.ols1(x, y, nw_lag=0)["se_nw"] - o["se_white"]) < 1e-15


def test_demo_and_power():
    big, small = R.demo(11, 5000, 0.07), R.demo(14, 20, 0.6)
    assert big["r2"] < 0.01 < 0.2 < small["r2"] and big["t"] > 5 > 2 > 0 and small["t"] < 2.5
    assert abs(R.n_needed(0.1) - 782.65) < 0.01
    assert 0.76 < R.power_sim(0.1, 783, sims=1000) < 0.84


def test_overlap_learning_window():
    true_sd, se, se_nw, t, t_nw, rej, rej_nw = R.overlap_sim(sims=120)
    assert se < true_sd / 3 and se_nw > 2 * se and rej > 0.4 and rej_nw < 0.25
    lc = R.learning_curve(sims=60, ns=(100, 1000, 10000))
    assert lc[0][2] < 0 < lc[2][2] and all(r[1] > r[2] for r in lc)
    w = R.window_sim(sims=4)
    best = min(w, key=lambda r: r[1])[0]
    assert 400 <= best <= 1500


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "regconf.cpp")
    d = cpprun.run(exe, "demo\n").splitlines()
    assert abs(float(d[1].split()[7]) - R.demo(14, 20, 0.6)["t"]) < 1e-4
    ov = cpprun.run(exe, "overlap\n").splitlines()[0].split()
    py = R.overlap_sim()
    assert abs(float(ov[3]) - py[0]) < 1e-5 and abs(float(ov[7]) - py[2]) < 1e-5
    ln = cpprun.run(exe, "learning\n").splitlines()
    pl = R.learning_curve()
    for a, b in zip(ln, pl):
        assert abs(float(a.split()[5]) - b[2]) < 1e-5
    wn = cpprun.run(exe, "window\n").splitlines()
    pw = R.window_sim()
    for a, b in zip(wn, pw):
        assert abs(float(a.split()[3]) - b[1]) < 1e-5
