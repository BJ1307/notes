import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import lasso_refit_exam as E  # noqa: E402
import lassorefit as L  # noqa: E402


def test_vif_identity_and_diagnose():
    X, y, _, _, _ = L.make_data()
    corr, vif, kappa = E.diagnose(X)
    # VIF_j = 1 / (1 − R_j²)，R_j² 来自把第 j 列对其余列回归
    for j, c in enumerate(X.columns):
        others = np.column_stack([np.ones(len(X)), X.drop(columns=c).to_numpy()])
        coef = np.linalg.lstsq(others, X[c].to_numpy(), rcond=None)[0]
        res = X[c].to_numpy() - others @ coef
        r2 = 1 - res @ res / np.sum((X[c] - X[c].mean()) ** 2)
        assert abs(vif[c] - 1 / (1 - r2)) < 1e-8
    assert vif[["x1", "x2", "x3"]].min() > 10 and vif[["x10", "x11", "x12"]].max() < 1.3
    assert abs(kappa - L.cond_number(X)) < 1e-9


def test_exam_selection_matches_module():
    X, y, _, _, _ = L.make_data()
    chosen, alpha = E.lasso_select(X, y)
    cv, _ = L.lasso_cv(X, y)
    assert abs(alpha - L.one_se_alpha(cv)) < 1e-12
    sel, _, _ = L.selected(X, y, alpha=alpha)
    assert chosen == sel and {"x1", "x4", "x10"} <= set(chosen)
    m = E.refit(X, y, chosen)
    tab = L.ols_table(X[chosen], y)
    assert np.allclose(m.coef_, tab["coef"].iloc[1:].to_numpy())


def test_soft_threshold():
    # 一维：min ½(z − b)² + λ|b| 的解是软阈值
    for z in (-2.0, -0.3, 0.0, 0.4, 1.7):
        lam = 0.5
        grid = np.linspace(-3, 3, 600001)
        b = grid[np.argmin(0.5 * (z - grid) ** 2 + lam * np.abs(grid))]
        assert abs(b - np.sign(z) * max(abs(z) - lam, 0)) < 1e-4


def test_post_selection_inflation():
    ps, pp, frac = L.post_selection_null(reps=60)
    assert np.mean(ps < 0.05) > 0.15 and np.mean(pp < 0.05) < 0.12
