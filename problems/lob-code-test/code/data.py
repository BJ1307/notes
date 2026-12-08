"""读数据、跑回放、建样本表，并把结果缓存到 .cache/（不提交到仓库）。

第一次运行会把 5 天数据各回放一遍（每天几秒到十几秒），之后直接读缓存。
所有讲义页面都从这里取数据，保证各页用的是同一份结果。
"""
import pickle
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
CACHE = HERE.parent / ".cache"
DAYS = ["20190610", "20190611", "20190612", "20190613", "20190614"]
DEV, TEST = DAYS[:4], DAYS[4]
TICK = 5


def _cached(name_fn):
    def deco(fn):
        @wraps(fn)
        def wrapper(*args):
            CACHE.mkdir(exist_ok=True)
            p = CACHE / (name_fn(*args) + ".pkl")
            if p.exists():
                return pickle.loads(p.read_bytes())
            out = fn(*args)
            p.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
            return out
        return wrapper
    return deco


def raw(day):
    return pd.read_csv(DATA / f"res_{day}.csv")


@_cached(lambda day: f"book_{day}")
def book(day):
    """Part 1 的输出（5 档）加上每行的排队信息 info。"""
    from book import replay
    return replay(raw(day), track=True)


@_cached(lambda day: f"events_{day}")
def events(day):
    from lobfeat import replay_events
    return replay_events(raw(day))


@_cached(lambda day: f"l3_{day}")
def l3(day):
    from pipeline import replay_l3
    return replay_l3(raw(day))


@_cached(lambda: "grid_G2_E2")
def grid_tables():
    """第一轮的样本表：G = 每秒网格（去掉开头和结尾各 60 秒），E = 每个不同时间戳一个样本（按事件）。
    再加上排队竞赛特征和去均值的不平衡（第一轮的 build.py + build2.py）。"""
    from lobfeat import grid_features, race_features
    grid, evt = [], []
    for d in DAYS:
        ev = events(d)
        end = ev["ts"].max()
        tg = np.arange(60_000_000, end - 60_000_000, 1_000_000)
        X, T = grid_features(ev, tg); X.insert(0, "t", tg); X.insert(0, "day", d)
        R = race_features(ev, tg)
        grid.append(pd.concat([X, T, R], axis=1))
        te = np.unique(ev["ts"]); te = te[(te >= 60_000_000) & (te < end - 60_000_000)]
        Xe, Te = grid_features(ev, te); Xe.insert(0, "t", te); Xe.insert(0, "day", d)
        Re = race_features(ev, te)
        evt.append(pd.concat([Xe, Te, Re], axis=1))
    G = pd.concat(grid, ignore_index=True); E = pd.concat(evt, ignore_index=True)
    for c_src, c_dst in (("imb1", "imb1_dm"), ("norders_imb", "norders_dm")):
        G[c_dst] = G[c_src] - G.groupby("day")[c_src].transform(
            lambda s: s.rolling(1800, min_periods=60).mean().shift(1)).fillna(0)
    return G, E


@_cached(lambda: "trade_samples_S")
def trade_table():
    """第二轮的样本表：每笔推断出的主动单一行（去掉开头和结尾各 60 秒）。"""
    from pipeline import infer_trades, trade_samples
    S = []
    for d in DAYS:
        ev = l3(d)
        tr = infer_trades(ev)
        sm = trade_samples(ev, tr); sm.insert(0, "day", d)
        end = ev.ts.max()
        S.append(sm[(sm.t >= 60e6) & (sm.t < end - 60e6)])
    return pd.concat(S, ignore_index=True)


@_cached(lambda: "trade_samples_S2")
def trade_table_with_join():
    """在每笔成交后排到被打那一侧队尾的精确模拟结果：是否成交、成交 5 秒后的盈亏。"""
    from pipeline import simulate_join
    S = trade_table()
    parts = []
    for d in DAYS:
        Sd = S[S.day == d]
        r = simulate_join(raw(d), l3(d), Sd)
        parts.append(Sd.assign(filled=r[:, 0].astype(bool), join_pnl=r[:, 1]))
    return pd.concat(parts, ignore_index=True)


@_cached(lambda day: f"removals_{day}")
def removals(day):
    """每次删除或减量：是否最优档、排队位置、当时队伍长度（用于检验成交推断）。"""
    from inference_check import removal_log
    return removal_log(raw(day))
