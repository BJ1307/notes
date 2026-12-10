"""第 54 题：各场景的结果符合理论；Python 和 C++ 的蒙特卡洛逐项一致。"""
import sys
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import olsassume as O  # noqa: E402


def test_ols_matches_numpy():
    rng = np.random.default_rng(0)
    X = np.stack([np.ones(50), rng.standard_normal(50), rng.standard_normal(50)], axis=1)
    y = X @ np.array([1.0, 2.0, -1.0]) + rng.standard_normal(50)
    b, v_cls, v_white, v_nw, e = O.ols_batch(X[None], y[None], nw_lag=0)
    assert np.allclose(b[0], np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.allclose(v_white, v_nw)                                   # 滞后 0 时 NW = White
    s2 = (e[0] @ e[0]) / (50 - 3)
    assert np.allclose(v_cls[0], s2 * np.linalg.inv(X.T @ X))


def test_theory():
    R = {s: O.run(s) for s in O.SCENARIOS}
    assert abs(R["baseline"]["bias"]) < 0.01 and 0.94 < R["baseline"]["cov_cls"] < 0.96
    assert R["hetero"]["cov_cls"] < 0.85 and R["hetero"]["cov_rob"] > 0.92
    assert R["autocorr"]["cov_cls"] < R["autocorr"]["cov_rob"] < 0.95
    assert abs(R["omitted"]["mean"] - O.ovb_formula()) < 0.02
    assert abs(R["measure"]["mean"] - O.attenuation()) < 0.02
    ratio = R["collinear"]["sd"] / R["baseline"]["sd"]
    assert abs(ratio - sqrt(O.vif())) < 0.4 and abs(R["collinear"]["bias"]) < 0.03
    assert 0.93 < R["small_skew"]["cov_cls"] < 0.96 and 0.93 < R["small_norm"]["cov_cls"] < 0.96
    assert R["stambaugh"]["bias"] > 0.1


def test_diagnostics():
    d = {s: O.diagnostics(s, reps=300) for s in ["baseline", "hetero", "autocorr", "omitted"]}
    assert d["hetero"]["white_rej"] > 0.9 and d["baseline"]["white_rej"] < 0.1
    assert d["autocorr"]["dw"] < 0.8 and abs(d["omitted"]["dw"] - 2) < 0.1
    assert d["omitted"]["white_rej"] < 0.1                              # 遗漏变量在残差里看不出来


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "olsassume.cpp")
    reps = 600
    for ln in cpprun.run(exe, f"sim {reps}\n").splitlines():
        v = ln.split()
        p = O.run(v[0], reps=reps)
        for key, val in zip(["mean", "bias", "sd", "se_cls", "se_rob"], v[1:6]):
            assert abs(p[key] - float(val)) < 1e-8, (v[0], key)
        assert abs(p["cov_cls"] - float(v[6])) <= 1.5 / reps and abs(p["cov_rob"] - float(v[7])) <= 1.5 / reps
