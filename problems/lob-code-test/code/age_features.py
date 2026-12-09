"""第 37 题补充：被删订单"挂了多久"（订单年龄）和"被吃掉后多快补回来"（补单速度）。

订单年龄：从订单进入当前排队位置算起（新增，或加量后重新排到队尾）到被删除或减量的时间。
"""
import numpy as np
import pandas as pd

import data
from lobfeat import ADD_BEST, REM_FRONT


def removal_ages(day):
    """每一行如果是最优档的删除或减量：被删的量、是否在队首、订单年龄（秒）。其余行为 0 / NaN。"""
    df = data.raw(day)
    _, info = data.book(day)
    ts = df.timestamp.to_numpy(); sd = df.side.to_numpy(); ac = df.action.to_numpy()
    ids = df.id.to_numpy(); qt = df.quantity.to_numpy()
    n = len(df)
    born, size = {}, {}
    q_rm = np.zeros(n); front = np.zeros(n, bool); age = np.full(n, np.nan)
    for i in range(n):
        key = (sd[i], ids[i])
        if ac[i] == "a":
            born[key] = ts[i]; size[key] = qt[i]
            continue
        if ac[i] == "m" and qt[i] > size[key]:            # 加量：失去优先权，重新排队，年龄归零
            born[key] = ts[i]; size[key] = qt[i]
            continue
        e = info[i]
        removed = size[key] if ac[i] == "d" else size[key] - qt[i]
        if e is not None and e[1]:                         # 最优档
            q_rm[i] = removed; front[i] = e[2] == 0; age[i] = (ts[i] - born[key]) / 1e6
        if ac[i] == "d":
            del born[key]; del size[key]
        else:
            size[key] = qt[i]
    return pd.DataFrame({"ts": ts, "side": sd, "q": q_rm, "front": front, "age": age})


def grid_age_features(day, t, window_us=1_000_000, old_s=1.0):
    """在时刻 t（数组）上，过去 window 内带方向的最优档删除量，按"队首 / 非队首且老 / 非队首且新"拆开。
    方向：卖方订单被删 = 看涨（+），买方被删 = 看跌（−）。"""
    R = removal_ages(day)
    s = np.where(R.side.to_numpy() == "a", 1.0, -1.0) * R.q.to_numpy()
    fr = R.front.to_numpy(); old = R.age.to_numpy() >= old_s
    parts = {"front_rm": s * fr, "back_old": s * (~fr & old), "back_young": s * (~fr & ~old & (R.q.to_numpy() > 0))}
    ts = R.ts.to_numpy()
    i_now = np.searchsorted(ts, t, side="right") - 1
    i_w = np.searchsorted(ts, t - window_us, side="right") - 1
    out = {}
    for k, v in parts.items():
        c = np.concatenate([[0.0], np.cumsum(v)])
        out[k] = c[i_now + 1] - c[i_w + 1]
    return pd.DataFrame(out)


def grid_refill(day, t, window_us=5_000_000):
    """补单速度：过去 window 内，每一边"在最优价新增的量"相对"从队首被吃掉的量"的对数比；卖方减买方。
    卖一补得比被吃得快 = 卖方在吸收买盘（看跌），所以预期和未来收益负相关。"""
    ev = data.events(day)
    ts, sd, cat, q = ev["ts"], ev["side"], ev["cat"], ev["qty"]
    out = {}
    for side in "ab":
        m = sd == side
        add = np.concatenate([[0.0], np.cumsum(np.where(m & (cat == ADD_BEST), q, 0.0))])
        rem = np.concatenate([[0.0], np.cumsum(np.where(m & (cat == REM_FRONT), q, 0.0))])
        i_now = np.searchsorted(ts, t, side="right") - 1
        i_w = np.searchsorted(ts, t - window_us, side="right") - 1
        A = add[i_now + 1] - add[i_w + 1]; Rm = rem[i_now + 1] - rem[i_w + 1]
        out[side] = np.log1p(A) - np.log1p(Rm)
    return pd.Series(out["a"] - out["b"], name="refill_imb")
