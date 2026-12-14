import numpy as np
import pandas as pd


def align(trades, quotes, latency="0ms"):
    q = quotes.sort_values("ts").copy()
    q["ts"] = q["ts"] + pd.Timedelta(latency)
    t = trades.sort_values("ts")
    m = pd.merge_asof(t, q, on="ts", by="sym", allow_exact_matches=False)
    mid = (m["bid"] + m["ask"]) / 2
    m["sign"] = np.sign(m["px"] - mid)
    tick = np.sign(m.groupby("sym")["px"].diff()).replace(0, np.nan)
    tick = tick.groupby(m["sym"]).ffill()
    m["sign"] = m["sign"].where(m["sign"] != 0, tick).fillna(0)
    m["eff_spread"] = 2 * (m["px"] - mid).abs() / mid
    return m


def bars(trades, quotes, freq="1min"):
    t = trades.assign(bar=trades["ts"].dt.floor(freq), pv=trades["px"] * trades["qty"])
    b = t.groupby(["sym", "bar"]).agg(open=("px", "first"), high=("px", "max"), low=("px", "min"),
                                     close=("px", "last"), volume=("qty", "sum"), n=("px", "size"), pv=("pv", "sum"))
    b["vwap"] = b.pop("pv") / b["volume"]
    grid = b.index.to_frame(index=False).rename(columns={"bar": "ts"}).sort_values("ts")
    q = quotes.sort_values("ts")[["ts", "sym", "bid", "ask"]]
    starts = pd.merge_asof(grid, q, on="ts", by="sym")
    q = pd.concat([q, starts]).dropna().sort_values(["sym", "ts"], kind="mergesort")
    q["bar"] = q["ts"].dt.floor(freq)
    end = q.groupby("sym")["ts"].shift(-1).fillna(q["bar"] + pd.Timedelta(freq))
    q["dur"] = (end.clip(upper=q["bar"] + pd.Timedelta(freq)) - q["ts"]).dt.total_seconds()
    q["w"] = (q["ask"] - q["bid"]) * q["dur"]
    s = q.groupby(["sym", "bar"])[["w", "dur"]].sum()
    b["tw_spread"] = s["w"] / s["dur"]
    return b
