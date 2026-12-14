import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_olscase as O
import cpprun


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


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_olscase.cpp"))
    out = subprocess.run([str(exe), "20000"], capture_output=True, text=True, check=True).stdout
    r2 = float(out.split("R2 =")[1].split()[0])
    assert 0.2 < r2 < 0.3
