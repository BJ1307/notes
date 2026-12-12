"""面包店：从零摸清顾客、再赚钱的整套流程（策略只能看到日期和原料价格；每跑完一段，看记录、再写下一段的策略）。

流程（第 3 节逐步讲）：
  第 1 段  比例扫描：只在平日开门，质量给足（120 克）、价格压低（1 元），每天换一种比例 → 卖出数 = 喜欢这个比例的来店人数
  第 2 段  对每一类顾客：质量扫描（价格 1 元）和价格扫描（质量 120 克）→ 质量门槛和最高价格的分布
  第 3 段  选出最赚钱的一类、质量和价格，试做两周，核对预测，量出周末倍数和波动
  第 4 段  每天按当天原料价格定价格和烤的数量，一直做到第 20000 天
"""
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import norm, poisson

SCAN_MASS, SCAN_PRICE, SCAN_BAKE = 120.0, 1.0, 400


# ---------------- 一个“按日期排好计划”的策略 ----------------

def scheduled(plan, start_day, start_date):
    """plan：每个平日用一个 (面粉, 黄油, 糖, 数量, 价格, 标签)。周末不开门（烤 0 个）。"""
    it = iter(plan)
    def strategy(state):
        if state["date"].weekday() >= 5:
            return 0, 0, 0, 0, 1.0, {"phase": "closed"}
        try:
            f, b, s, n, p, tag = next(it)
        except StopIteration:
            return 0, 0, 0, 0, 1.0, {"phase": "idle"}
        return f, b, s, n, p, dict(phase=tag[0], key=tag[1], fr=f / (f + b + s), br=b / (f + b + s), mass=f + b + s, price=p)
    return strategy


def weekdays_needed(n_items, world=None):
    """从模拟器的今天开始，凑够 n 个平日一共要几天（中间的周末不开门）。"""
    if world is None:
        weeks, rem = divmod(n_items, 5)
        return weeks * 7 + rem
    k = 0
    while n_items > 0:
        n_items -= world.date(world.day + k).weekday() < 5
        k += 1
    return k


# ---------------- 第 1 段：比例扫描 ----------------

def ratio_grid(step=0.05):
    out = []
    for f in np.arange(0.30, 0.7501, step):
        for b in np.arange(0.10, 0.6001, step):
            s = 1 - f - b
            if 0.0499 <= s <= 0.3501:
                out.append((round(f, 3), round(b, 3), round(s, 3)))
    return out


def ratio_plan(grid):
    return [(r[0] * SCAN_MASS, r[1] * SCAN_MASS, r[2] * SCAN_MASS, SCAN_BAKE, SCAN_PRICE, ("ratio", i)) for i, r in enumerate(grid)]


def find_segments(grid, sold, stop_share=0.3, radius=0.051, max_k=4):
    """一个一个挑峰：取还没被“认领”的卖得最多的比例，把它周围 0.05 以内的格子都认领掉，
    再挑下一个；卖出数低于最高峰的 30% 就停。每个峰的中心用它认领的格子按卖出数加权平均来修正。"""
    cells = [dict(r=np.array(r), v=v, owner=None) for r, v in zip(grid, sold)]
    top = max(sold)
    centres = []
    while len(centres) < max_k:
        free = [c for c in cells if c["owner"] is None]
        if not free:
            break
        pk = max(free, key=lambda c: c["v"])
        if pk["v"] < stop_share * top:
            break
        k = len(centres)
        mine = [c for c in free if np.abs(c["r"] - pk["r"]).max() <= radius]
        for c in mine:
            c["owner"] = k
        W = sum(c["v"] for c in mine)
        r = sum(c["r"] * c["v"] for c in mine) / W
        centres.append(dict(ratio=tuple(float(v) for v in r), peak=tuple(float(v) for v in pk["r"]), sold=pk["v"], weight=W))
    return merge_close(centres)


def merge_close(centres, gap=0.08):
    """两个中心离得比任何人的容忍度还近（0.08 以内），多半是同一群人的一块平顶被网格切成了两半：按权重合并。"""
    out = []
    for c in centres:
        for o in out:
            if np.abs(np.array(o["ratio"]) - np.array(c["ratio"])).max() < gap:
                w1, w2 = o["weight"], c["weight"]
                o["ratio"] = tuple((np.array(o["ratio"]) * w1 + np.array(c["ratio"]) * w2) / (w1 + w2))
                o["weight"] = w1 + w2; o["merged"] = o.get("merged", 1) + 1
                break
        else:
            out.append(dict(c))
    return out


# ---------------- 第 2 段：质量和价格扫描 ----------------

MASSES = list(range(50, 121, 10))
PRICES = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]


def curve_plan(centres):
    plan = []
    for k, c in enumerate(centres):
        r = np.array(c["ratio"])
        for m in MASSES:
            plan.append((*(r * m), SCAN_BAKE, SCAN_PRICE, (f"mass{k}", m)))
        for p in PRICES:
            plan.append((*(r * SCAN_MASS), SCAN_BAKE, p, (f"price{k}", p)))
    return plan


def fit_survival(x, y, rising):
    """把扫描曲线拟合成正态分布：质量门槛 P(门槛 ≤ m) 递增，最高价格 P(最高价 ≥ p) 递减。"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    top = max(y.max(), 1)
    f = (lambda v, mu, sd, a: a * norm.cdf((v - mu) / sd)) if rising else (lambda v, mu, sd, a: a * norm.sf((v - mu) / sd))
    p0 = (np.median(x), (x.max() - x.min()) / 4, top)
    (mu, sd, a), _ = curve_fit(f, x, y, p0=p0, bounds=([x.min() - 50, 0.05, 0], [x.max() + 50, 100, 3 * top]))
    return dict(mu=mu, sd=sd, level=a)


def fit_segments(centres, rows):
    out = []
    for k, c in enumerate(centres):
        ms = [r for r in rows if r.get("phase") == f"mass{k}"]
        ps = [r for r in rows if r.get("phase") == f"price{k}"]
        thr = fit_survival([r["key"] for r in ms], [r["sold"] for r in ms], rising=True)
        wtp = fit_survival([r["key"] for r in ps], [r["sold"] for r in ps], rising=False)
        level = (thr["level"] + wtp["level"]) / 2             # 平日来店、又喜欢这个比例的人数
        out.append(dict(ratio=c["ratio"], level=level, thr=(thr["mu"], thr["sd"]), wtp=(wtp["mu"], wtp["sd"])))
    return out


def predicted_demand(seg, m, p, weekend_factor=1.0):
    return seg["level"] * weekend_factor * norm.cdf((m - seg["thr"][0]) / seg["thr"][1]) * norm.sf((p - seg["wtp"][0]) / seg["wtp"][1])


def best_offer(seg, costs, weekend_factor=1.0, masses=np.arange(50, 141, 1.0), prices=np.arange(0.5, 8.0, 0.05)):
    """给定当天原料价格：在 (质量, 价格) 网格上最大化 (价格 − 成本) × 预测需求。"""
    r = np.array(seg["ratio"])
    c_per_g = float(r @ costs)
    M, P = np.meshgrid(masses, prices, indexing="ij")
    D = predicted_demand(seg, M, P, weekend_factor)
    prof = (P - M * c_per_g) * D
    i, j = np.unravel_index(prof.argmax(), prof.shape)
    return float(masses[i]), float(prices[j]), float(D[i, j]), float(prof[i, j])


def newsvendor(lam, price, unit_cost, disp=1.0):
    """需求近似泊松（方差 = disp × 均值）：烤到“卖完的概率 = 成本 / 价格”为止。"""
    if price <= unit_cost or lam <= 0:
        return 0
    q = 1 - unit_cost / price
    return int(np.ceil(lam + norm.ppf(q) * np.sqrt(disp * lam)))


# ---------------- 第 3、4 段：定下来以后每天怎么做 ----------------

def make_exploit(seg, weekend_factor, disp=1.0, adapt=True, mean_costs=None):
    fixed = None
    if not adapt:
        fixed = best_offer(seg, mean_costs)
    def strategy(state):
        costs = np.array([state["flour_cost"], state["butter_cost"], state["sugar_cost"]])
        wk = state["date"].weekday() >= 5
        wf = weekend_factor if wk else 1.0
        if adapt:
            m, p, lam, _ = best_offer(seg, costs, wf)
        else:
            m, p = fixed[0], fixed[1]; lam = predicted_demand(seg, m, p, wf)
        r = np.array(seg["ratio"])
        unit = m * float(r @ costs)
        n = newsvendor(lam, p, unit, disp)
        return *(r * m), n, p, dict(phase="exploit", mass=m, price=p, lam=lam, weekend=int(wk), n=n, grams=tuple(r * m))
    return strategy


def run_raw(world, total_days=20000):
    """和 run_pipeline 一样做前两段，但不拟合、直接在扫描点上挑最大的（第 3.7 节的陷阱），然后照着做到最后。"""
    from sim import START
    rows = []
    grid = ratio_grid()
    rows += world.run(scheduled(ratio_plan(grid), world.day, START), weekdays_needed(len(grid), world))
    sold = [next(r["sold"] for r in rows if r.get("phase") == "ratio" and r["key"] == i) for i in range(len(grid))]
    centres = find_segments(grid, sold)
    plan = curve_plan(centres)
    rows += world.run(scheduled(plan, world.day, START), weekdays_needed(len(plan), world))
    mean_costs = np.mean([[r["flour_cost"], r["butter_cost"], r["sugar_cost"]] for r in rows], axis=0)
    v, k, m, p, d = raw_choice(centres, rows, mean_costs)
    g = np.array(centres[k]["ratio"]) * m
    def strategy(state):
        costs = np.array([state["flour_cost"], state["butter_cost"], state["sugar_cost"]])
        wk = state["date"].weekday() >= 5
        lam = d * (1.7 if wk else 1.0)
        n = newsvendor(lam, p, float(g @ costs))
        return *g, n, p, dict(phase="exploit", mass=m, price=p, lam=lam, weekend=int(wk), n=n, grams=tuple(g))
    rows += world.run(strategy, total_days - len(rows))
    return rows, dict(choice=(v, k, m, p, d))


def run_pipeline(world, total_days=20000, adapt=True, verbose=False):
    """在一个模拟世界上从头到尾跑一遍，返回每天的记录和中间结论。"""
    from sim import START
    rows = []
    # 第 1 段
    grid = ratio_grid()
    n1 = weekdays_needed(len(grid), world)
    rows += world.run(scheduled(ratio_plan(grid), world.day, START), n1)
    sold = [next(r["sold"] for r in rows if r.get("phase") == "ratio" and r["key"] == i) for i in range(len(grid))]
    centres = find_segments(grid, sold)
    # 第 2 段
    plan = curve_plan(centres)
    n2 = weekdays_needed(len(plan), world)
    rows += world.run(scheduled(plan, world.day, START), n2)
    segs = fit_segments(centres, rows)
    mean_costs = np.mean([[r["flour_cost"], r["butter_cost"], r["sugar_cost"]] for r in rows], axis=0)
    offers = [best_offer(s, mean_costs) for s in segs]
    k = int(np.argmax([o[3] for o in offers]))
    seg = segs[k]
    # 第 3 段：试做两周，量周末倍数和波动（周末倍数先猜 1.5，按卖出数修正）
    trial = make_exploit(seg, 1.5, disp=1.0)
    def trial_bake_more(state):
        out = list(trial(state)); out[3] = int(out[3] * 1.6) + 20     # 多烤一些，免得卖完、看不到真实需求
        out[5] = dict(out[5], phase="trial"); return tuple(out)
    rows += world.run(trial_bake_more, 14)
    tr = [r for r in rows if r.get("phase") == "trial"]
    wd = [r["sold"] / r["lam"] for r in tr if not r["weekend"]]
    we = [r["sold"] / r["lam"] * 1.5 for r in tr if r["weekend"]]
    scale = np.mean(wd)                                     # 预测的整体偏差
    seg = dict(seg, level=seg["level"] * scale)
    wf = np.mean(we) / scale
    resid = [(r["sold"] - r["lam"] * scale * (wf / 1.5 if r["weekend"] else 1)) for r in tr]
    disp = max(0.5, np.var(resid) / np.mean([r["sold"] for r in tr]))
    # 第 4 段
    used = len(rows)
    rows += world.run(make_exploit(seg, wf, disp, adapt=adapt, mean_costs=mean_costs), total_days - used)
    info = dict(grid=grid, grid_sold=sold, centres=centres, segs=segs, offers=offers, chosen=k, seg=seg,
                weekend_factor=wf, disp=disp, days=dict(ratio=n1, curves=n2, trial=14, exploit=total_days - used))
    return rows, info


def raw_choice(centres, rows, costs):
    """不拟合、直接在扫描到的点上挑“价格 − 成本”乘“两个筛子的比例”最大的组合（第 3.7 节的陷阱）。"""
    best = None
    for k, c in enumerate(centres):
        r = np.array(c["ratio"])
        sm = {x["key"]: x["sold"] for x in rows if x.get("phase") == f"mass{k}"}
        sp = {x["key"]: x["sold"] for x in rows if x.get("phase") == f"price{k}"}
        top = (max(sm.values()) + max(sp.values())) / 2
        for m in MASSES:
            for p in PRICES:
                d = top * (sm[m] / top) * (sp[p] / top)
                v = (p - m * float(r @ costs)) * d
                if best is None or v > best[0]:
                    best = (v, k, m, p, d)
    return best


# ---------------- 评估：用模拟器的真实期望需求算每天的期望盈亏（去掉运气） ----------------

def expected_sales(lam, n):
    """需求近似泊松(lam)，烤 n 个：E[min(D, n)]。"""
    if n <= 0 or lam <= 0:
        return 0.0
    k = np.arange(n)
    return float((k * poisson.pmf(k, lam)).sum() + n * poisson.sf(n - 1, lam))


def expected_pnl_rows(world, rows):
    out = []
    for r in rows:
        if r.get("phase") != "exploit":
            out.append(r["pnl"]); continue
        m, p = r["mass"], r["price"]
        g = np.array(r["grams"])
        lam = world.expected_demand(g, p, r["weekend"] == 1)
        unit = float(g @ np.array([r["flour_cost"], r["butter_cost"], r["sugar_cost"]]))
        out.append(p * expected_sales(lam, r["n"]) - unit * r["n"])
    return np.array(out)


def oracle_static(world, ratio, masses=range(60, 131, 2), prices=np.arange(1.0, 6.01, 0.05)):
    """上帝视角：按真实期望需求、在平均原料价格下选质量和价格（之后每天只按真实 λ 调整烤的数量）。"""
    import sim
    r = np.array(ratio); c = float(r @ sim.COST_MEAN)
    best = None
    for m in masses:
        g = r * m
        for p in prices:
            lam = (5 * world.expected_demand(g, p, False) + 2 * world.expected_demand(g, p, True)) / 7
            v = (p - m * c) * lam
            if best is None or v > best[0]:
                best = (v, m, p)
    return best


if __name__ == "__main__":
    import sim
    w = sim.Bakery(0)
    rows, info = run_pipeline(w, 20000)
    print("找到的比例中心", [tuple(round(v, 3) for v in c["ratio"]) for c in info["centres"]])
    for s, o in zip(info["segs"], info["offers"]):
        print("  人数", round(s["level"], 1), "门槛", [round(v, 1) for v in s["thr"]], "最高价", [round(v, 2) for v in s["wtp"]], "最优", [round(v, 2) for v in o])
    print("选了第", info["chosen"], "类；周末倍数", round(info["weekend_factor"], 2), "离散度", round(info["disp"], 2), info["days"])
    pnl = np.array([r["pnl"] for r in rows])
    print("总盈亏", round(pnl.sum()), " 探索期", round(pnl[:sum(list(info["days"].values())[:3])].sum()), " 每天（利用期）", round(pnl[-info["days"]["exploit"]:].mean(), 1))
