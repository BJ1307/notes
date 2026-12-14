import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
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


def test_missing_and_ordinal():
    X, z, _ = CC.make_survey()
    Xm = CC.drop_answers(X, 0.4)
    assert 0.35 < (Xm < 0).mean() < 0.45
    O = CC.onehot(Xm, 4).reshape(len(X), 15, 4)
    assert np.array_equal(O.sum(2), (Xm >= 0).astype(float))
    res = CC.missing_compare(X, z, (0.0, 0.4))
    assert res[0][1] > 0.8 and res[1][1] > 0.6 and res[1][1] >= res[1][3] - 0.02
    Xo, zo = CC.make_ordinal()
    r = CC.ordinal_compare(Xo, zo)
    assert r["k-means（当数值）"] > r["k-modes（当类别）"] + 0.1
