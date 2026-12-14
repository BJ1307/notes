import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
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
    uni = F.top_univariate(X, y, 6)
    assert len({j % 6 for j in a}) > len({j % 6 for j in uni})   # 比按单变量排序覆盖更多不同的因子
    lab, _ = F.cluster_reps(X, np.ones(X.shape[1]))
    assert len(np.unique(lab)) == 6 and all(len({j % 6 for j in np.flatnonzero(lab == c)}) == 1 for c in np.unique(lab))


def test_stage1_on_reduced_problem():
    rng = np.random.default_rng(1)
    ic = rng.normal(0, 0.02, (200, 12))
    ic[:20] += 0.04                                           # 20 个稳定的
    ic[20:40, :4] += 0.15                                     # 20 个只在第 0 期（前 4 片）有用、合并后也很大
    sc = F.scores(ic)
    stab = list(sc.values())[2]
    top = F.take_top(stab, 20)
    assert np.mean(top < 20) > 0.85
    assert np.mean(np.argsort(-np.abs(ic.mean(1)))[:20] >= 20) > 0.5   # 只看合并的 IC 会被局部特征占满


def test_extensions():
    IC = F.slice_ic_all()
    gr, mu = F.gate_rates(IC)
    assert abs(gr["noise"][0] - gr["noise"][1]) < 0.01 and gr["signal"][0] > 0.8
