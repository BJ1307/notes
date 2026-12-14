import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import robusthp as R  # noqa: E402


def test_robust_closed_form():
    g, Rv, params = R.landscape(5, 0.02)
    fine = np.linspace(-0.2, 1.2, 14001)
    d = 0.02 * np.random.default_rng(0).standard_normal(200000)
    i = 120
    mc = np.mean(sum(R.bump(R.THETA[i] + d, *p) for p in params))
    assert abs(mc - Rv[i]) < 3e-3


def test_smoothing_beats_raw_and_nested_tracks_tau():
    rows = {k: (m, se, sp) for k, m, se, sp in R.evaluate(
        {k: R.METHODS[k] for k in ("直接取最大", "平滑 h=0.02", "平滑 h=0.16", "嵌套验证选 h")}, reps=80)}
    assert rows["直接取最大"][0] > 10 * rows["平滑 h=0.02"][0]
    assert rows["直接取最大"][2] > 0.5 and rows["平滑 h=0.02"][2] == 0
    assert rows["平滑 h=0.16"][0] > rows["平滑 h=0.02"][0]
    assert rows["嵌套验证选 h"][0] < 3 * rows["平滑 h=0.02"][0] + 1e-3
    opt = R.noise_only(100)
    assert opt[0] > 0.2 and abs(opt[3]) < 0.1


def test_extensions():
    raw, floor, corr = R.estimate_tau(0.02, reps=60)
    assert abs(corr - 0.02) < 0.004 and floor < 0.01
    td = R.two_dim(reps=40)
    assert td["乘积核，各方向用自己的 τ"][0] < td["两个方向都用 0.02"][0] < td["直接取最大"][0]
