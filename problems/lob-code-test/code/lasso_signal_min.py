"""Part 2 最简版：从 Part 1 输出（带排队信息）到 Lasso 信号，一个文件写完。

输入是每天一张事件表，每行一条订单更新，列：ts, side, pos, rm_qty, bp0, bq0, ap0, aq0, nb0, na0。
pos 是被删的单在最优档队伍里排第几（0 = 队首，-1 = 不是最优档的删除），rm_qty 是这次删掉的手数。
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

TICK = 5
FEATS = ["size", "moved", "qty_imb", "count_imb", "log_hit_q"]


def samples(ev, h=5):
    ts = ev.ts.to_numpy()
    mid = ((ev.bp0 + ev.ap0) / 2).to_numpy()
    col = {c: ev[c].to_numpy() for c in ["bq0", "aq0", "nb0", "na0"]}
    hit = ev[ev.pos == 0].reset_index()
    tr = hit.groupby(["ts", "side"]).agg(qty=("rm_qty", "sum"), i0=("index", "first")).reset_index()
    t = tr.ts.to_numpy()
    s = np.where(tr.side == "a", 1, -1)
    a = np.searchsorted(ts, t, "right") - 1
    b = tr.i0.to_numpy() - 1
    hq = np.where(s == 1, col["aq0"][a], col["bq0"][a])
    oq = np.where(s == 1, col["bq0"][a], col["aq0"][a])
    hn = np.where(s == 1, col["na0"][a], col["nb0"][a])
    on = np.where(s == 1, col["nb0"][a], col["na0"][a])
    jh = np.searchsorted(ts, t + h * 1_000_000, "right") - 1
    return pd.DataFrame({
        "t": t, "s": s,
        "size": np.log1p(tr.qty.to_numpy()),
        "moved": s * (mid[a] - mid[b]) / TICK,
        "qty_imb": (oq - hq) / (oq + hq),
        "count_imb": (on - hn) / (on + hn),
        "log_hit_q": np.log1p(hq),
        "y": s * (mid[jh] - mid[a]) / TICK,
    })


def trim(D, ev, edge=60_000_000):
    return D[(D.t >= edge) & (D.t < ev.ts.max() - edge)]


def fit(D, alpha=0.001):
    sc = StandardScaler().fit(D[FEATS])
    m = Lasso(alpha=alpha, max_iter=10000).fit(sc.transform(D[FEATS]), D.y.clip(-3, 3))
    return lambda E: m.predict(sc.transform(E[FEATS]))


def lodo(days, alpha=0.001):
    out = {}
    for d in days:
        train = pd.concat([days[k] for k in days if k != d])
        out[d] = np.corrcoef(fit(train, alpha)(days[d]), days[d].y)[0, 1]
    return out


if __name__ == "__main__":
    import sys
    days = {}
    for f in sys.argv[1:]:
        ev = pd.read_csv(f)
        days[f] = trim(samples(ev), ev)
    print(lodo(days))
