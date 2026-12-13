import numpy as np
import pandas as pd


def snapshot(est, d, max_age=365):
    live = est[(est.ts <= d) & (est.ts > d - pd.Timedelta(days=max_age))]
    return live.sort_values("ts").groupby(["stock", "analyst"])["target"].last()


def features(est, px, dates, lag=30):
    out = []
    for d in dates:
        now = snapshot(est, d)
        before = snapshot(est, d - pd.Timedelta(days=lag))
        stocks = now.index.get_level_values("stock")
        ir = np.log(now.to_numpy() / px.loc[d, stocks].to_numpy())
        rev = np.log(now / before.reindex(now.index)).dropna()
        g = pd.Series(ir, index=now.index).groupby(level="stock")
        f = pd.DataFrame({"n": g.size(), "ir_med": g.median(), "ir_disp": g.std()})
        f["rev"] = rev.groupby(level="stock").mean()
        f["breadth"] = np.sign(rev).groupby(level="stock").mean()
        f["date"] = d
        out.append(f.reset_index())
    return pd.concat(out, ignore_index=True)
