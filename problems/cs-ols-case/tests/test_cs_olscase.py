import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import cs_olscase as O
import olscase_exam as E
import olscase_reg_exam as RG


def test_ols_matches_lstsq_and_r2():
    df = O.make_data(n=2000)
    X = O.design(df, square=("x1",))
    b, _, _ = O.ols(X, df.y)
    b2 = np.linalg.lstsq(X.to_numpy(), df.y.to_numpy(), rcond=None)[0]
    assert np.allclose(b, b2)
    yh = X.to_numpy() @ b
    assert abs(O.r2(df.y, yh) - O.corr2(df.y, yh)) < 1e-10      # 有截距时 R² = corr²


def test_dummy_trap_and_ladder():
    df = O.make_data(n=2000)
    Xfull = O.design(df, drop_first=False).to_numpy()
    assert np.linalg.matrix_rank(Xfull) == Xfull.shape[1] - 2    # 两个类别变量，各少一个秩
    rows = O.ladder(df)
    assert rows[1][2] > rows[0][2] + 0.03                         # 平方项有用
    assert abs(rows[2][2] - rows[1][2]) < 0.004 and abs(rows[3][2] - rows[1][2]) < 0.004   # 交互项几乎不变
    assert rows[2][4] < rows[1][4] + 0.002 and rows[3][4] < rows[1][4] + 0.002


def test_lasso_ridge():
    df = O.make_data(n=2000)
    X = O.design(df, square=("x1",), inter=(("x1", "x2"),)).to_numpy()
    Xs, _ = O.standardize(X, X)
    y = df.y.to_numpy()
    assert np.allclose(O.ridge(Xs, y, 0.0), np.linalg.lstsq(Xs, y, rcond=None)[0])
    b = O.lasso(Xs, y, 0.05)
    assert b[3] == 0.0 and b[5] == 0.0                            # x3 和 x1·x2 被压成 0


def test_exam_code_and_diagnostics():
    df = O.make_data()
    X1 = E.design(df, {"x1^2": df.x1 ** 2})
    fit, res = E.ols(X1, df.y)
    Xo = O.design(df, square=("x1",))
    b, se, tv = O.ols(Xo, df.y)
    assert abs(fit.beta["x1^2"] - b[list(Xo.columns).index("x1^2")]) < 1e-12 and abs(E.r2(df.y, df.y - res) - 0.24299) < 1e-4
    d2 = O.with_outlier(df)
    X2 = E.design(d2, {"x1^2": d2.x1 ** 2})
    h, std, cook = O.influence(X2, d2.y)
    assert abs(h.sum() - X2.shape[1]) < 1e-9 and cook[-1] > 100 * cook[:-1].max()
    F, p = O.f_test(X1, E.design(df, {"x1^2": df.x1 ** 2, "a": df.x1 * (df.x5 == "mid"), "b": df.x1 * (df.x5 == "high")}), df.y)
    assert p > 0.3
    A = X1.to_numpy(); mu, sd = A.mean(0), A.std(0); mu[0], sd[0] = 0, 1
    As = (A - mu) / sd
    assert np.allclose(RG.ridge(As, df.y.to_numpy(), 0.0), np.linalg.lstsq(As, df.y.to_numpy(), rcond=None)[0])
    assert np.allclose(RG.lasso(As, df.y.to_numpy(), 0.03), O.lasso(As, df.y.to_numpy(), 0.03, 200), atol=1e-8)


def test_cpp_exam_matches_python():
    import os
    import subprocess
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
    import cpprun
    import olscase_exam as E
    import olscase_reg_exam as RG
    df = O.make_data()
    fn = os.path.join(tempfile.mkdtemp(), "data.csv"); df.to_csv(fn, index=False, float_format="%.17g")
    exe = str(cpprun.compile_cpp(Path(__file__).resolve().parents[1] / "code" / "olscase_exam.cpp"))
    out = subprocess.run([exe, fn], capture_output=True, text=True, check=True).stdout.strip().split("\n")
    X1 = E.design(df, {"x1^2": df.x1 ** 2}); fit, _ = E.ols(X1, df.y)
    assert np.abs(np.array([float(l.split()[1]) for l in out[:10]]) - fit.beta.to_numpy()).max() < 1e-6
    assert np.abs(np.array([float(l.split()[2]) for l in out[:10]]) - fit.se.to_numpy()).max() < 1e-6
    A, y = X1.to_numpy(), df.y.to_numpy()
    assert np.abs(np.array([float(v) for v in out[11].split()[1:]]) - RG.ridge(A, y, 100)).max() < 1e-6
    assert np.abs(np.array([float(v) for v in out[12].split()[1:]]) - RG.lasso(A, y, 0.05)).max() < 1e-6


def test_white_se_beats_classical_for_high_noise_group():
    import olscase_exam as E
    B, S, W = [], [], []
    for s in range(150):
        d = O.make_data(seed=100 + s); A = E.design(d, {"x1^2": d.x1 ** 2}).to_numpy(); y = d.y.to_numpy()
        K = np.linalg.inv(A.T @ A); b = K @ A.T @ y; e = y - A @ b
        B.append(b[8]); S.append(np.sqrt(e @ e / (len(y) - A.shape[1]) * K[8, 8])); W.append(np.sqrt((K @ ((A * e[:, None] ** 2).T @ A) @ K)[8, 8]))
    true = np.std(B)
    assert abs(np.mean(W) - true) < abs(np.mean(S) - true)
