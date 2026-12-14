import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_regchain as G
import cpprun


def test_closed_forms():
    X, y = G.make_data()
    assert np.allclose(G.ols(X, y), np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.allclose(G.ridge(X, y, 0.0), G.ols(X, y))
    v = G.vif(X)
    assert v[0] > 8 and v[4] < 1.2


def test_lasso_methods_agree_and_zero():
    X, y = G.make_data()
    b, _ = G.lasso_cd(X, y, 0.1)
    assert b[3] == 0.0 and G.kkt_gap(X, y, b, 0.1) < 1e-9
    assert np.allclose(G.lasso_ista(X, y, 0.1), b, atol=1e-5)
    s = G.lasso_subgradient(X, y, 0.1)
    assert s[3] != 0.0 and abs(s[3]) < 1e-3                       # 次梯度法：接近 0 但不是 0


def test_variance_bias():
    a, b = G.variance_bias(3, trials=100_000)
    assert abs(a - 2 / 3) < 0.01 and abs(b - 1) < 0.015


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_regchain.cpp"))
    out = subprocess.run([str(exe), "0.1"], capture_output=True, text=True, check=True).stdout
    assert float(out.split("KKT 违反量 ")[1].split()[0]) < 1e-9
