"""跑完整流程（几个不同的随机世界）、上帝视角和简单做法，结果存到 data/results.json。"""
import json
from pathlib import Path

import numpy as np

import bakery as B
import sim

DAYS = 20000


def fixed_strategy(grams, n, price):
    def s(state):
        return *grams, n, price, dict(phase="fixed")
    return s


def oracle_strategy(world, ratio, m, p):
    r = np.array(ratio); g = r * m
    lam = {False: world.expected_demand(g, p, False), True: world.expected_demand(g, p, True)}
    def s(state):
        costs = np.array([state["flour_cost"], state["butter_cost"], state["sugar_cost"]])
        wk = state["date"].weekday() >= 5
        n = B.newsvendor(lam[wk], p, float(g @ costs), disp=0.7)
        return *g, n, p, dict(phase="exploit", mass=m, price=p, lam=lam[wk], weekend=int(wk), n=n, grams=tuple(g))
    return s


def summary(world, rows, info=None):
    pnl = np.array([r["pnl"] for r in rows])
    exp = B.expected_pnl_rows(world, rows)
    ex = [i for i, r in enumerate(rows) if r.get("phase") == "exploit"]
    out = dict(total=float(pnl.sum()), total_expected=float(exp.sum()),
               explore=float(pnl[:ex[0]].sum()) if ex else 0.0, explore_days=ex[0] if ex else 0,
               exploit_mean=float(pnl[ex].mean()) if ex else float(pnl.mean()),
               exploit_mean_expected=float(exp[ex].mean()) if ex else float(exp.mean()))
    if info:
        out.update(segs=[dict(ratio=list(s["ratio"]), level=s["level"], thr=list(s["thr"]), wtp=list(s["wtp"])) for s in info["segs"]],
                   offers=[list(o) for o in info["offers"]], chosen=info["chosen"], weekend_factor=float(info["weekend_factor"]),
                   disp=float(info["disp"]), days=info["days"])
    return out


def main():
    res = {}
    # 世界 0：完整记录（画图用）
    w = sim.Bakery(0)
    rows, info = B.run_pipeline(w, DAYS)
    res["world0"] = summary(w, rows, info)
    res["grid"] = [list(g) for g in info["grid"]]; res["grid_sold"] = info["grid_sold"]
    res["centres"] = [dict(ratio=list(c["ratio"]), peak=list(c["peak"]), merged=c.get("merged", 1)) for c in info["centres"]]
    res["scans"] = [dict(phase=r["phase"], key=r["key"], sold=r["sold"]) for r in rows if str(r.get("phase", "")).startswith(("mass", "price"))]
    res["trial"] = [dict(sold=r["sold"], lam=r["lam"], weekend=r["weekend"]) for r in rows if r.get("phase") == "trial"]
    ex = [r for r in rows if r.get("phase") == "exploit"][:140]
    res["exploit_sample"] = [dict(price=r["price"], mass=r["mass"], n=r["n"], sold=r["sold"], lam=r["lam"], weekend=r["weekend"],
                                  butter=r["butter_cost"], pnl=r["pnl"]) for r in ex]
    res["pnl_head"] = [dict(pnl=r["pnl"], phase=str(r.get("phase"))) for r in rows[:420]]
    res["phase_pnl"] = {}
    for r in rows:
        ph = str(r.get("phase"))
        ph = "mass/price" if ph.startswith(("mass", "price")) else ph
        res["phase_pnl"].setdefault(ph, [0, 0.0]); res["phase_pnl"][ph][0] += 1; res["phase_pnl"][ph][1] += r["pnl"]
    # 同一个世界：不按原料价格调价
    w = sim.Bakery(0)
    rows2, info2 = B.run_pipeline(w, DAYS, adapt=False)
    res["world0_noadapt"] = summary(w, rows2)
    # 陷阱：不拟合、直接挑扫描点里最大的
    w = sim.Bakery(0)
    rows5, info5 = B.run_raw(w, DAYS)
    res["raw"] = dict(summary(w, rows5), choice=[float(v) for v in info5["choice"]])
    # 上帝视角
    w = sim.Bakery(0)
    v, m, p = B.oracle_static(w, sim.TYPES[0]["ratio"])
    rows3 = w.run(oracle_strategy(w, sim.TYPES[0]["ratio"], m, p), DAYS)
    res["oracle"] = dict(summary(w, rows3), mass=m, price=p, weekday_profit=v)
    # 简单做法：凭感觉做一个 80 克、经典比例、3 元，每天烤 150 个
    w = sim.Bakery(0)
    rows4 = w.run(fixed_strategy((44, 28, 8), 150, 3.0), DAYS)
    res["naive"] = summary(w, rows4)
    # 别的随机世界
    res["worlds"] = []
    for seed in (1, 2, 3, 4):
        w = sim.Bakery(seed)
        r_, i_ = B.run_pipeline(w, DAYS)
        res["worlds"].append(dict(seed=seed, **{k: v for k, v in summary(w, r_, i_).items() if k in ("total", "explore", "explore_days", "exploit_mean", "chosen", "segs")}))
    Path("data").mkdir(exist_ok=True)
    Path("data/results.json").write_text(json.dumps(res, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    r = main()
    for k in ("world0", "world0_noadapt", "raw", "oracle", "naive"):
        print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in r[k].items() if a in ("total", "total_expected", "explore", "explore_days", "exploit_mean", "exploit_mean_expected", "mass", "price", "choice")})
    for w in r["worlds"]:
        print(w["seed"], round(w["total"]), round(w["explore"]), w["explore_days"], round(w["exploit_mean"], 1), w["chosen"], len(w["segs"]))
    print(r["phase_pnl"])
