"""检查讲义里引用的事实：v5 能从生成器原样重建；数据的几条硬事实；最优停止公式。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / "code"), str(HERE / "code" / "project" / "research"), str(HERE / "code" / "project" / "tools")]
import stopping as S  # noqa: E402

D = HERE / "code" / "derived"


def test_v5_regenerates_from_generator():
    import gen_v4
    v5 = gen_v4.gen(FBAUTO=True, FB=10, Q=100000, NODH=True, SELLTH=True, DUMPL=True)
    assert v5 == (HERE / "code" / "project" / "strategies" / "v5.tpu").read_text()


def test_quote_facts():
    q = pd.read_csv(D / "quotes_theo.csv.gz")
    assert len(q) == 17986 and set(q.sym) == {"GPUNV", "LIBAI", "SPCE", "ZAI"}
    rng = q.groupby("sym").agg(lo=("bid", "min"), hi=("ask", "max")).sort_values("lo")
    assert (rng.lo.values[1:] > rng.hi.values[:-1]).all()            # 价格区间互不重叠
    gap = q.sort_values("c0").c0.diff().dropna()
    assert gap.min() == 8 and abs((gap == 8).mean() - 0.298) < 0.002  # 至少隔 8 个时钟；约 30% 背靠背
    for k in range(8):                                                # 8 个字段在连续 8 个时钟到达
        assert (q[f"c{k}"] == q.c0 + k).all()
    mis = (q.bid + q.ask) / 2 - q.th7
    z = mis.groupby(q.sym).mean() / mis.groupby(q.sym).std()
    assert ((z < -0.10) & (z > -0.14)).all()                          # 中间价比 theo 低约 0.12σ


def test_win_curve_and_summary():
    d = pd.read_csv(D / "o1_latency_curve.csv").set_index("k")
    assert (d.loc[-1:6, "rate"] == 1.0).all() and d.loc[-2, "rate"] < 0.02
    assert abs(d.loc[7, "rate"] - 0.88) < 0.01 and abs(d.loc[9, "rate"] - 0.72) < 0.01
    assert "net  125,420.23" in (D / "v5_summary.txt").read_text()


def test_optimal_stopping_barrier():
    F, s, lam = 25.0, 8.0, 0.0117
    b = np.linspace(F, 300, 20001)
    v = S.value_of_barrier(b, 0.0, F, s, lam)
    assert abs(b[v.argmax()] - S.barrier(F, s, lam)) < 0.05
    # 离散时间的动态规划给出的门槛和连续公式差不到 10%（差别来自一步跨 s 的离散性）
    for s_, p in ((8.0, 0.0117), (4.0, 0.0117)):
        e_dp = S.dp_threshold(F, s_, p)
        assert abs(e_dp - S.barrier(F, s_, -np.log(1 - p))) / S.barrier(F, s_, -np.log(1 - p)) < 0.1
