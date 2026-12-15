import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import cs_featchoice as F


def test_equivalent_rankings():
    X, y = F.hourly_panel(n=4000)
    sl, r, t = F.single_stats(X, y)
    assert np.allclose(sl, r, atol=1e-10)                              # 标准化后斜率 = 相关
    assert (np.argsort(-abs(r)) == np.argsort(-abs(t))).all()


def test_multiple_r2_range():
    lo, hi = F.r12_range(0.2, 0.1)
    g = np.linspace(lo, hi, 20001)[1:-1]
    R2 = F.multiple_r2(0.2, 0.1, g)
    assert abs(R2.min() - 0.04) < 1e-8 and abs(g[R2.argmin()] - 0.5) < 1e-3
    assert abs(F.multiple_r2(0.2, 0.1, hi - 1e-9) - 1) < 1e-4
    assert abs(F.corr_data_check(0.2, 0.1, -0.9, n=300_000) - np.sqrt(F.multiple_r2(0.2, 0.1, -0.9))) < 0.01


def test_collinear_and_ridge():
    D = F.collinear_demo()
    assert D["rel_dyhat"] < 1e-10 and D["rel_dX"] < 0.02
    assert abs(D["perp_pred"][1] / D["perp_pred"][0] - 2) < 1e-3        # 最小奇异值减半 → 这个方向的预测翻倍
    a, p = F.mc_pred_sd(trials=1000)
    sd = list(D["pred_sd"].values())
    assert abs(a / sd[0] - 1) < 0.08 and abs(p / sd[1] - 1) < 0.08
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 1000)); y = rng.standard_normal(200)
    b1 = F.ridge_dual(X, y, 0.5); b2, _ = F.ridge_cg(X, y, 0.5)
    assert np.abs(b1 - b2).max() < 1e-7


def test_min_norm_and_cg_small():
    assert F.gd_min_norm(steps=2000)[0] < 1e-8
    out = F.cg_trace(np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([1.0, 2.0]))
    assert len(out) == 3 and np.allclose(out[-1], [1 / 11, 7 / 11])


def test_null_max_t():
    m, frac = F.null_max_t(trials=5000)
    assert 2.6 < m < 2.9 and frac > 0.97


def test_bonferroni_and_suppressor():
    from scipy.stats import norm
    assert abs(norm.isf(0.025 / 100) - 3.48) < 0.01
    X, Y = F.hourly_panel(); _, _, T = F.single_stats(X, Y)
    assert abs(T[15]) > 3.48 and abs(T[42]) < 3.48
    r1, r12 = 0.2, 0.5
    b1, b2 = r1 / (1 - r12**2), -r12 * r1 / (1 - r12**2)
    assert abs(b1 * r1 + b2 * 0 - r1**2 / (1 - r12**2)) < 1e-12
