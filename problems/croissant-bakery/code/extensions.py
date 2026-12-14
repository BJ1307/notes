"""拓展：同一个配方（经典、94 克、2.60 元），只改“每天烤多少”的规则，在同一串随机数下比较盈亏。
结果写进 data/extensions.json。"""
import json

import numpy as np
from scipy.stats import norm

import sim

RATIO = np.array([0.549, 0.350, 0.101])
G = RATIO * 94                     # 每个可颂三种原料的克数
P = 2.60
_W = sim.Bakery(0)
LAM = _W.expected_demand(G, P, False)          # 平日真实的平均需求（上帝视角，只用来把“公式的差别”单独拿出来）
WF = _W.expected_demand(G, P, True) / LAM      # 周末倍数
DISP = 0.5                                     # 方差 / 均值（试做两周量出来的）


def newsvendor(unit, wk):
    lam = LAM * (WF if wk else 1.0)
    return int(np.ceil(lam + norm.ppf(1 - unit / P) * np.sqrt(DISP * lam)))


def bake_mean(unit, wk):          # 拓展 2：只烤平均需求
    return int(round(LAM * (WF if wk else 1.0)))


def forget_weekend(unit, wk):     # 拓展 1：周末也按平日烤
    return newsvendor(unit, False)


def run(rule, seed=0, days=14000):
    env = sim.Bakery(seed)

    def strategy(s):
        unit = G @ [s["flour_cost"], s["butter_cost"], s["sugar_cost"]]
        wk = s["date"].weekday() >= 5
        return *G, rule(unit, wk), P, dict(wk=int(wk))

    rows = env.run(strategy, days)
    wk = np.array([r["wk"] for r in rows])
    pnl = np.array([r["pnl"] for r in rows])
    sold = np.array([r["sold"] for r in rows])
    return dict(weekday=float(pnl[wk == 0].mean()), weekend=float(pnl[wk == 1].mean()), all=float(pnl.mean()),
                sold_weekend=float(sold[wk == 1].mean()), pnl=pnl.tolist(), wk=wk.tolist())


def hand_gap(lam, p=P, c=0.76, disp=0.5):
    """正态近似：烤 λ（z = 0）比报童最优（z*）每天少赚 σ·[p·L(0) − p·φ(z*)]。"""
    s = np.sqrt(disp * lam)
    z = norm.ppf(1 - c / p)
    return float(s * (p * norm.pdf(0) - p * norm.pdf(z)))


if __name__ == "__main__":
    out = {name: run(rule) for name, rule in (("newsvendor", newsvendor), ("mean", bake_mean), ("forget", forget_weekend))}
    for v in out.values():
        v.pop("pnl"); v.pop("wk")
    out["lam"], out["wf"] = LAM, WF
    out["hand_gap_weekday"] = hand_gap(LAM)
    out["hand_gap_weekend"] = hand_gap(LAM * WF)
    json.dump(out, open("data/extensions.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
