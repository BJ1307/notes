import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import wls as W  # noqa: E402


def test_collinearity():
    C = W.collinearity(rhos=(0.0, 0.99), reps=600)
    assert abs(C[0.99]["sd_b1"] / C[0.99]["theory"] - 1) < 0.1
    assert C[0.99]["flip"] > 0.08 and C[0.99]["ns_but_joint"] > 0.5 and C[0.0]["ns_but_joint"] == 0
    assert C[0.99]["sd_sum"] < 0.2 and C[0.99]["sd_pred_off"] > 5 * C[0.99]["sd_pred_on"]


def test_wls_efficiency():
    R = W.wls_compare(reps=800)
    assert R["eff"]["WLS：真实权重 1/σ²"] > 2 and R["eff"]["WLS：权重弄反（∝ σ²）"] < 0.5
    assert all(abs(m - 2) < 0.02 for m in R["mean"].values())             # 都无偏
    H = W.wls_homo(reps=600)
    assert H["WLS：误以为 σ ∝ x，权重 1/x²"][1] < 0.5 and H["可行 WLS：先估计方差"][1] > 0.85

