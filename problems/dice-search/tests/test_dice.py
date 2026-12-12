import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import dice as Dc  # noqa: E402
import cpprun  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_dice_search", str(HERE.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_index_table_python_cpp_and_exam_agree():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "dice.cpp"))
    t, c = Dc.index_table(), Dc.table(exe)
    m = np.isfinite(c)
    assert (np.isfinite(t[:, :61]) == m).all() and np.abs(t[:, :61][m] - c[m]).max() < 1e-9
    assert abs(t[0, 0] - 76.0) < 0.06 and abs(exam.idx[0, 0] - 76.0) < 0.11          # 新骰子的指数
    assert t[6, 1] < 63 < 70 < t[7, 1] < 76 < t[8, 1] < 82                             # 51–59 继续，61–70 继续，71–80 换
    assert Dc.p60_fresh() == Fr(1627, 252000)
    assert abs(Dc.renewal_cost(7) - 78.75) < 0.01 and abs(Dc.renewal_cost(7, True) - 84.47) < 0.01


def test_permutation_posterior_by_importance_sampling():
    L = [10, 6, 2, 0, 0, 0, 0, 0, 0, 0]
    k = [1, 3, 2, 0, 0, 0, 0, 0, 0, 0]
    exact = Dc.marginals(L, k)
    assert abs(exact[0, 10] - 1) < 1e-12 and exact[1, 10] == 0 and np.allclose(exact.sum(axis=1), 1)
    import itertools                                                       # 只有前 3 个骰子有观察，其余 7 个权重都是 1：
    acc = np.zeros((4, 11))                                                # 枚举前 3 个骰子的 720 种面数，精确核对
    for a, b, c in itertools.permutations(range(1, 11), 3):
        w = 1.0
        for j, v in enumerate((a, b, c)):
            lo = max(L[j], 1)
            w *= (lo / v) ** k[j] if v >= lo else 0.0
        if w == 0:
            continue
        acc[0, a] += w; acc[1, b] += w; acc[2, c] += w
        for v in set(range(1, 11)) - {a, b, c}:
            acc[3, v] += w / 7                                             # 第 4 个骰子在剩下 7 个面数里等可能
    acc /= acc.sum(axis=1, keepdims=True)
    assert np.abs(acc - exact[:4]).max() < 1e-12


def test_policies_rank_as_expected():
    d = np.load(HERE.parent / "code" / "sim.npz")
    cost = {m: d[m + "_cost"].mean() for m in ("naive", "interview", "myopic", "index", "cindex")}
    assert cost["cindex"] <= cost["index"] < cost["interview"] < cost["myopic"] < cost["naive"]
    assert 74 < cost["index"] < 77 and cost["index"] - cost["cindex"] < 2
    rng = np.random.default_rng(1)
    py = np.array([exam.play(rng) for _ in range(3000)])                     # 考场版（Python）和 C++ 的指数策略一致
    assert abs(py.mean() - cost["index"]) < 4 * py.std() / np.sqrt(len(py))
