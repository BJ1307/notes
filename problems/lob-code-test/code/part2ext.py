"""Part 2 的两个拓展：只剩一张单时的成交推断；测试日 IC 的置信区间（按时间分块重抽样）。"""
import numpy as np
import pandas as pd

import data
from data import DAYS


def single_order_cases():
    """最优档“只剩一张单”时被删的情况（队首删除、队伍长度 1），按同一微秒、同一方向是否还有别的最优档队首删除分类。
    有同伴 = 一笔扫单的一部分，基本可以确定是成交。对照：队伍长度 ≥ 2 的队首删除有同伴的比例。"""
    rows = []
    for d in DAYS:
        ev = data.l3(d)
        R = data.removals(d)
        R = R[R.best & (R.pos == 0) & (R.kind == "d")].copy()
        R["ts"] = ev.ts.to_numpy()[R.row.to_numpy()]
        cnt = R.groupby(["ts", "side"]).size().rename("n_same").reset_index()
        R = R.merge(cnt, on=["ts", "side"], how="left")
        R["swept"] = R.n_same >= 2
        rows.append(R.assign(day=d))
    return pd.concat(rows, ignore_index=True)


def ic(p, y):
    return float(np.corrcoef(p, y)[0, 1])


def ic_intervals(p, y, t, block_us=60_000_000, reps=2000, seed=0):
    """IC 的 95% 区间：一种把样本当作独立的、逐个重抽；一种按时间切成 block_us 长的块，整块重抽（保留块内的相关）。"""
    rng = np.random.default_rng(seed)
    p, y, t = np.asarray(p), np.asarray(y), np.asarray(t)
    n = len(y)
    iid = [ic(p[k], y[k]) for k in (rng.integers(0, n, n) for _ in range(reps))]
    blk = (t - t.min()) // block_us
    groups = [np.flatnonzero(blk == b) for b in np.unique(blk)]
    G = len(groups)
    boot = []
    for _ in range(reps):
        k = np.concatenate([groups[g] for g in rng.integers(0, G, G)])
        boot.append(ic(p[k], y[k]))
    return ic(p, y), np.percentile(iid, [2.5, 97.5]), np.percentile(boot, [2.5, 97.5]), G
