import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import r2pca as R  # noqa: E402


def test_slopes_and_r2():
    byx, bxy, r = R.slopes(R.X1, R.Y1)
    assert abs(byx - 1.1) < 1e-12 and abs(bxy - 5.5 / 8.75) < 1e-12
    assert abs(byx * bxy - r * r) < 1e-12
    assert abs(R.r2(R.Y1, 1.1 + 1.1 * R.X1) - r * r) < 1e-12


def test_pca_between_and_invariant():
    byx, bxy, _ = R.slopes(R.X1, R.Y1)
    b = R.pca_slope(R.X1, R.Y1)
    assert byx < b < 1 / bxy
    angs = [R.line_angle_after_rotation(R.X1, R.Y1, t, "pca") for t in np.linspace(0, 3, 13)]
    assert max(angs) - min(angs) < 1e-9
    ols = [R.line_angle_after_rotation(R.X1, R.Y1, t) for t in (0.0, 0.5, 1.0)]
    assert max(ols) - min(ols) > 1


def test_insample_monotone():
    ins, outs = R.r2_vs_regressors(n=30, kmax=10, reps=20, seed=1)
    assert np.all(np.diff(ins) >= -1e-12)
    assert outs[-1] < outs[0]
