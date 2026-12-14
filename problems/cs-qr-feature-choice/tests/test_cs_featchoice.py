import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_featchoice as F
import cpprun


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


def test_collinear_and_ridge():
    D = F.collinear_demo()
    assert D["rel_dyhat"] < 1e-10 and D["rel_dX"] < 0.02
    assert abs(D["perp_pred"][1] / D["perp_pred"][0] - 2) < 1e-3        # 最小奇异值减半 → 这个方向的预测约翻倍
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 1000)); y = rng.standard_normal(200)
    b1 = F.ridge_dual(X, y, 0.5); b2, _ = F.ridge_cg(X, y, 0.5)
    assert np.abs(b1 - b2).max() < 1e-7


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_featchoice.cpp"))
    out = subprocess.run([str(exe), "300", "3000", "0.1"], capture_output=True, text=True, check=True).stdout
    assert float(out.split("‖Xᵀy‖ = ")[1].split("，")[0]) < 1e-8
