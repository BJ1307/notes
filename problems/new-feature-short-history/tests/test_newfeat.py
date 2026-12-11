import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import newfeat as F  # noqa: E402


def test_methods_ranking_and_bias():
    p = F.make_panel()
    res, g = F.all_methods(p)
    ic = {k: v[0] for k, v in res.items()}
    two = ic["两步：老模型 + 新特征的增量（残差回归）"]
    assert two > ic["只用老特征（2000 天）"] + 0.003
    assert two > ic["只用重叠的 60 天、全部一起回归"] + 0.003
    assert two > ic["缺失填 0 + 缺失指示列（2000 天）"]
    assert abs(two - ic["（参照）真实参数"]) < 0.002
    assert abs(g - F.GAMMA) < 0.01
    c = F.impute_coefs(p)
    assert abs(c["X1 系数"][0] - c["X1 系数"][1]) < 0.01 and abs(c["Z 系数"][0] - c["Z 系数"][1]) < 0.015


def test_recent_window_power():
    d20, _ = F.recent_improvement(n_rep=300, W=20)
    d250, sd = F.recent_improvement(n_rep=300, W=250)
    assert (d20 <= 0).mean() > 0.15 and (d250 <= 0).mean() < 0.05
    assert 200 < F.days_needed(d250.mean(), sd) < 600


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "newfeat.cpp"))
    out = dict((l.split()[0], l.split()[1:]) for l in cpprun.run(exe, "1\n").strip().split("\n"))
    p = F.make_panel()
    res, g = F.all_methods(p)
    names = {"old_only": "只用老特征（2000 天）", "overlap_only": "只用重叠的 60 天、全部一起回归",
             "two_step": "两步：老模型 + 新特征的增量（残差回归）", "impute_indicator": "缺失填 0 + 缺失指示列（2000 天）"}
    for k, v in names.items():
        assert abs(float(out[k][1]) - res[v][0]) < 1e-8 and abs(float(out[k][3]) - res[v][2]) < 1e-8
    assert abs(float(out["gamma_perp"][0]) - g) < 1e-9
