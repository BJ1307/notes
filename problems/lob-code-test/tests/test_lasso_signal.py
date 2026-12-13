"""Part 2 详解页：考场最简版和研究库逐列一致；Lasso 的几条性质在小例子上成立。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import data  # noqa: E402
import lasso_signal_min as M  # noqa: E402
from pipeline import infer_trades, trade_samples  # noqa: E402


def test_min_version_matches_library_features():
    for d in (data.DAYS[0], data.DAYS[-1]):
        ev = data.l3(d)
        a = M.trim(M.samples(ev), ev).sort_values(["t", "s"]).reset_index(drop=True)
        b = trade_samples(ev, infer_trades(ev))
        b = b[(b.t >= 60e6) & (b.t < ev.ts.max() - 60e6)].sort_values(["t", "s"]).reset_index(drop=True)
        assert len(a) == len(b)
        for c in M.FEATS:
            assert np.allclose(a[c], b[c]), c
        assert np.allclose(a.y, b.y5)


def test_lasso_soft_threshold_and_selection():
    from lassodetail import Lasso  # 同一个 sklearn 类
    rng = np.random.default_rng(0)
    m = 20000
    z = rng.standard_normal(m)
    x1 = z; x2 = 0.97 * z + np.sqrt(1 - 0.97 ** 2) * rng.standard_normal(m)   # 两个高度相关的特征
    y = 0.3 * x2 + rng.standard_normal(m)
    Z = np.c_[x1, x2]; Z = (Z - Z.mean(0)) / Z.std(0); yc = y - y.mean()
    c = Z.T @ yc / m; r = Z[:, 0] @ Z[:, 1] / m
    ols = np.array([c[0] - r * c[1], c[1] - r * c[0]]) / (1 - r ** 2)
    assert np.allclose(ols, np.linalg.lstsq(Z, yc, rcond=None)[0])
    coef = Lasso(alpha=0.05, max_iter=100000, tol=1e-10).fit(Z, yc).coef_
    assert coef[0] == 0 and coef[1] > 0                           # 只留下和目标更相关的那一个


def test_min_version_runs_end_to_end_on_synthetic_days():
    rng = np.random.default_rng(1)
    days = {}
    for d in range(3):
        n = 3000
        D = pd.DataFrame({c: rng.standard_normal(n) for c in M.FEATS})
        D["y"] = 0.5 * D.count_imb - 0.3 * D.moved + rng.standard_normal(n)
        days[d] = D
    out = M.lodo(days, alpha=0.01)
    assert all(0.3 < v < 0.7 for v in out.values())
