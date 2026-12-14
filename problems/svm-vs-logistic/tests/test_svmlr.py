import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import roc_exam as E  # noqa: E402
import svmlr as S  # noqa: E402


def test_roc_matches_sklearn_and_naive():
    rng = np.random.default_rng(1)
    for _ in range(5):
        s = rng.normal(size=400).round(1)
        y = (rng.random(400) < 0.4).astype(int)
        f, t = E.roc_curve(s, y)
        fs, ts, _ = roc_curve(y, s, drop_intermediate=False)
        f2, t2 = S.roc_naive(s, y)
        assert np.allclose(f, fs) and np.allclose(t, ts) and np.allclose(f, f2) and np.allclose(t, t2)
        a = roc_auc_score(y, s)
        assert abs(E.auc(s, y) - a) < 1e-12 and abs(S.auc_rank(s, y) - a) < 1e-12 and abs(S.auc_pairs(s, y) - a) < 1e-12


def test_support_vectors_only():
    eff = S.far_points_effect()
    assert eff["线性 SVM"] < 1e-8 and eff["逻辑回归"] > 1e-4


def test_outlier_pattern():
    r = S.outlier_study(points=((12.0, 6.0), (0.5, 0.5)), seeds=range(10))
    assert r[(12.0, 6.0)]["逻辑回归"] > r[(12.0, 6.0)]["线性 SVM"]
    assert r[(0.5, 0.5)]["线性 SVM"] > r[(0.5, 0.5)]["逻辑回归"]
