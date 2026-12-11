import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_feature_selection_10k", str(Path(__file__).resolve().parent.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 各题都有 exam.py，按路径加载，避免同名模块互相覆盖
import fsel as F  # noqa: E402


def small(seed=0, n=600, p=40):
    rng = np.random.default_rng(seed)
    S = rng.standard_normal((n, 6))
    X = np.column_stack([0.8 * S[:, j % 6] + 0.6 * rng.standard_normal(n) for j in range(p)])
    y = S @ np.array([0.5, -0.4, 0.3, 0.2, -0.2, 0.1]) + rng.standard_normal(n)
    return X, y


def test_forward_and_clusters():
    X, y = small()
    a = F.forward_orth(X, y, 6)
    assert a == exam.forward_select(X, y, 6)
    uni = F.top_univariate(X, y, 6)
    assert len({j % 6 for j in a}) > len({j % 6 for j in uni})   # 比按单变量排序覆盖更多不同的因子
    lab = exam.corr_clusters(X)
    assert len(np.unique(lab)) == 6 and all(len({j % 6 for j in np.flatnonzero(lab == c)}) == 1 for c in np.unique(lab))


def test_stage1_on_reduced_problem():
    rng = np.random.default_rng(1)
    ic = rng.normal(0, 0.02, (200, 12))
    ic[:20] += 0.04                                           # 20 个稳定的
    ic[20:40, :4] += 0.15                                     # 20 个只在前 4 片有用、合并后也很大
    groups = [np.arange(12) // 4 == v for v in range(3)]
    top = exam.stable_screen(ic, groups, keep=20)
    assert np.mean(top < 20) > 0.85
    assert np.mean(np.argsort(-np.abs(ic.mean(1)))[:20] >= 20) > 0.5   # 只看合并的 IC 会被局部特征占满


def test_cpp_matches(tmp_path):
    exe = tmp_path / "fs"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "fsel.cpp"),
                    "-o", str(exe)], check=True)
    X, y = small(2)
    inp = f"{len(y)} {X.shape[1]} 8\n" + "\n".join(" ".join(f"{v:.17g}" for v in np.r_[row, yy]) for row, yy in zip(X, y))
    out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.splitlines()
    assert [int(ln.split()[3]) for ln in out] == F.forward_orth(X, y, 8)
