import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import screen as S  # noqa: E402

D = S.make_data(0)


def test_univariate_and_stream():
    u = S.univariate(D["X"], D["y"])
    j = 7
    b = np.polyfit(D["X"][:, j], D["y"], 1)[0]
    assert abs(u["slope"][j] - b) < 1e-10
    st = S.Stream(D["X"].shape[1])
    for k in range(10):
        m = D["year"] == k
        st.update(D["X"][m], D["y"][m])
    assert np.abs(st.result()["t"] - u["t"]).max() < 1e-9
    assert abs(u["t"][151]) < 2 < abs(u["t"][150])            # 抑制变量单独看不显著
    assert 151 in S.isis(D["X"], D["y"], 30, 20) and 151 not in S.sis(D["X"], D["y"], 100)
    p = np.r_[np.full(5, 1e-6), np.full(95, 0.5)]
    assert list(S.bh(p)) == [0, 1, 2, 3, 4]


def test_pca_issues_and_hft():
    st = S.pc_stability()
    assert st["100 个块因子，强度相同"]["cos_pc1"] < 0.3 < 0.9 < st["100 个块因子，强度相同"]["sub_min"]
    assert st["再加一个更强的全局因子"]["cos_pc1"] > 0.99
    sc = S.scale_issue(D)
    assert sc["第 500 个特征乘以 100"]["load"] > 0.99 and sc["先标准化"]["load"] < 0.1
    d, s = S.hft_stability("dense"), S.hft_stability("sparse")
    assert d["Ridge"]["r2"] > d["Lasso"]["r2"] and s["Lasso"]["r2"] > s["Ridge"]["r2"]
    assert d["Lasso"]["jaccard"] < 0.5


def test_extensions():
    sc = S.scaling(ps=(250, 1000), reps=1)
    assert sc[1][2] > sc[0][2]                      # XᵀX 的时间随 p 增长得比单变量快
    sb = S.selection_bias(D)
    a, b = sb["真正有用"][1:]
    assert abs(a - b) < 0.02
    if "无用" in sb:
        assert abs(sb["无用"][2]) < sb["无用"][1] / 2
