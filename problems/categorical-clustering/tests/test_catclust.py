import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import catclust as CC  # noqa: E402


def test_onehot_distance_is_twice_hamming():
    X, _, _ = CC.make_survey(N=50)
    O = CC.onehot(X, 4)
    d2 = ((O[:, None, :] - O[None, :, :]) ** 2).sum(2)
    assert np.array_equal(d2, 2 * CC.hamming(X, X))


def test_methods_recover_groups():
    X, z, fav = CC.make_survey()
    res = CC.compare(X, z, 3)
    oracle = CC.ari(CC.oracle_labels(X, fav), z)
    assert res["k-modes"] > 0.8 and res["潜在类别分析（EM）"] > 0.8
    assert res["层次聚类（汉明，平均连接）"] < 0.6          # 平均连接在汉明距离上容易失败
    assert all(v <= oracle + 0.02 for v in res.values())
    lab, cen, cost, it = CC.kmodes(X, 3)
    assert sorted(map(tuple, cen)) == sorted(map(tuple, fav))   # 众数中心恰好是真实的偏好选项
    bics = [CC.lca_best(X, K)["bic"] for K in range(1, 6)]
    assert int(np.argmin(bics)) + 1 == 3


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "kmodes.cpp"))
    X, _, _ = CC.make_survey(N=300, M=10, seed=7)
    s = "300 10 4 3 5 42\n" + "\n".join(" ".join(map(str, r)) for r in X) + "\n"
    out = cpprun.run(exe, s).split("\n")
    lab, cen, cost, it = CC.kmodes(X, 3, 4, n_init=5, seed=42)
    head = out[0].split()
    assert int(head[1]) == cost and int(head[3]) == it
    assert [int(v) for v in head[5:8]] == list(np.bincount(lab, minlength=3))
    for k in range(3):
        assert [int(v) for v in out[1 + k].split()[1:]] == list(cen[k])
