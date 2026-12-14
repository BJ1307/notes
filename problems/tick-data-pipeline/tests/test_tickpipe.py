import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import tick_exam as E  # noqa: E402
import tickpipe as T  # noqa: E402


def test_clean_and_align():
    tr, q = T.simulate()
    tr2, q2, log = T.clean(tr, q)
    assert log["盘前盘后的成交"] == 20 and log["价格不为正的成交"] == 5 and log["交叉或锁定的报价"] == 40
    m = E.align(tr2, q2)
    assert m["bid"].notna().all() and (m["sign"] == m["true_side"]).mean() > 0.95
    # 每笔成交对到的报价时间都严格早于成交
    qq = q2.sort_values("ts")
    for _, r in m.sample(200, random_state=0).iterrows():
        prev = qq[(qq["sym"] == r["sym"]) & (qq["ts"] < r["ts"])].iloc[-1]
        assert prev["bid"] == r["bid"] and prev["ask"] == r["ask"]


def test_bars_against_loop():
    tr, q = T.simulate(syms=("AAA",), quotes_per_day=(3000,), px0=(50.0,), dirty=False)
    b = E.bars(tr, q)
    t0 = b.index.get_level_values("bar")[5]
    t1 = t0 + pd.Timedelta("1min")
    w = tr[(tr["ts"] >= t0) & (tr["ts"] < t1)]
    row = b.loc[("AAA", t0)]
    assert row["volume"] == w["qty"].sum() and abs(row["vwap"] - (w["px"] * w["qty"]).sum() / w["qty"].sum()) < 1e-12
    # 时间加权价差：逐秒小步长数值积分核对
    grid = pd.date_range(t0, t1, freq="10ms", inclusive="left")
    qs = q.sort_values("ts")
    idx = np.searchsorted(qs["ts"].to_numpy(), grid.to_numpy(), side="right") - 1
    sp = (qs["ask"].to_numpy() - qs["bid"].to_numpy())[idx]
    assert abs(sp.mean() - row["tw_spread"]) < 3e-5


def test_bench_consistent():
    r = T.bench(50_000)
    assert r["same"] and r["numpy_ns"] < r["python_ns"]


def test_checks_added():
    import pandas as pd
    ab = T.ab_feed(n=200_000)
    assert ab["gaps_found"] == ab["gap_runs"] and ab["loss_ab"] < 0.0005
    ex = pd.DataFrame({"sym": "X", "bid": [10.00, 10.00, 10.00, 10.00, 9.99], "bsz": [500, 700, 700, 700, 600],
                       "ask": [10.02, 10.02, 10.02, 10.01, 10.01], "asz": [300, 300, 100, 400, 400]})
    assert T.ofi_per_update(ex)["ofi"].tolist() == [0, 200, 200, -400, -700]
    tr0, q0 = T.simulate()
    tr, q, log = T.clean(tr0, q0)
    for k in ("盘前盘后的成交", "价格不为正的成交", "交叉或锁定的报价"):
        assert log[k] == T.DIRTY[k]
    import tick_exam as E
    b = E.bars(tr, q)
    s, bar = b.index[0]
    assert abs(b.loc[(s, bar), "tw_spread"] - T.tw_spread_grid(q, s, bar)) < 1e-5
