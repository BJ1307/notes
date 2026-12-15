import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import cs_regchain as G
import regchain_exam as E


def test_closed_forms():
    X, y = G.make_data()
    assert np.allclose(G.ols(X, y), np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.allclose(G.ridge(X, y, 0.0), G.ols(X, y))
    v = G.vif(X)
    assert v[0] > 8 and v[4] < 1.2
    Xa = np.vstack([X, np.sqrt(10) * np.eye(6)]); ya = np.r_[y, np.zeros(6)]
    assert np.allclose(np.linalg.lstsq(Xa, ya, rcond=None)[0], G.ridge(X, y, 10))


def test_exam_matches_module():
    X, y = G.make_data()
    assert np.allclose(E.ols(X, y), G.ols(X, y)) and np.allclose(E.ridge(X, y, 10), G.ridge(X, y, 10))
    assert np.allclose(E.vif(X), G.vif(X))
    assert np.abs(E.lasso_cd(X, y, 0.1) - G.lasso_cd(X, y, 0.1)[0]).max() < 1e-6


def test_lasso_methods_agree_and_zero():
    X, y = G.make_data()
    b, _ = G.lasso_cd(X, y, 0.1)
    assert b[3] == 0.0 and G.kkt_gap(X, y, b, 0.1) < 1e-9
    assert np.allclose(G.lasso_ista(X, y, 0.1), b, atol=1e-5)
    s = G.lasso_subgradient(X, y, 0.1)
    assert s[3] != 0.0 and abs(s[3]) < 1e-3                       # 次梯度法：接近 0 但不是 0
    lmax = np.abs(X.T @ y / len(y)).max()
    assert (G.lasso_cd(X, y, lmax * 1.001)[0] == 0).all() and G.lasso_cd(X, y, lmax * 0.98)[0][0] > 0


def test_drop_and_mse():
    X, y = G.make_data()
    assert G.drop_by_corr(X, y, G.NAMES) == [0, 2, 4, 5]
    keep_vif, _ = G.drop_by_vif(X, G.NAMES)
    assert G.test_mse(keep_vif) > G.test_mse([0, 2, 4, 5]) + 0.1


def test_variance_bias():
    a, b = G.variance_bias(3, trials=100_000)
    assert abs(a - 2 / 3) < 0.01 and abs(b - 1) < 0.015


def test_cpp_exam_matches_python():
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
    import cpprun
    import regchain_exam as E
    X, Y = G.make_data()
    exe = str(cpprun.compile_cpp(Path(__file__).resolve().parents[1] / "code" / "regchain_exam.cpp"))
    inp = f"{len(Y)} {X.shape[1]}\n" + "\n".join(" ".join(f"{v:.17g}" for v in list(r) + [y]) for r, y in zip(X, Y))
    out = subprocess.run([exe], input=inp, capture_output=True, text=True, check=True).stdout.split("\n")
    res = {l.split()[0]: np.array([float(v) for v in l.split()[1:]]) for l in out if l}
    py = {"ols": E.ols(X, Y), "ridge": E.ridge(X, Y, 10), "vif": E.vif(X), "lasso": E.lasso_cd(X, Y, 0.1)}
    for k, v in py.items():
        assert np.abs(res[k] - v).max() < 1e-8


def test_ridge_df_and_variance_divisor():
    X, Y = G.make_data()
    ev = np.linalg.eigvalsh(X.T @ X)
    for lam in (1, 10, 50):
        H = X @ np.linalg.solve(X.T @ X + lam * np.eye(6), X.T)
        assert abs(np.trace(H) - (ev / (ev + lam)).sum()) < 1e-9
    n = 5
    mse = lambda c: 2 * (n - 1) * c**2 + ((n - 1) * c - 1) ** 2
    cs = np.linspace(0.1, 0.3, 20001)
    assert abs(cs[np.argmin(mse(cs))] - 1 / (n + 1)) < 1e-4
