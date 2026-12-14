# 考场版：notebook 里五个格子。环境（这里是重构的模拟器）给 run(策略, 天数)，返回每天的记录
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import curve_fit
import sim
env = sim.Bakery(0)
weekend = lambda s: s["date"].weekday() >= 5

def plan(items):                              # 平日按清单一天一个，周末不开门；清单项 = (面粉, 黄油, 糖, 数量, 价格, 记录)
    todo = list(items)
    def f(state):
        if weekend(state) or not todo:
            return 0, 0, 0, 0, 1.0, {}
        return todo.pop(0)
    return f

def days(n):                                  # 从今天起凑够 n 个平日要跑几天
    k = 0
    while n:
        n -= env.date(env.day + k).weekday() < 5
        k += 1
    return k

# ① 比例扫描：质量给足 120 克、价格压到 1 元，只剩“比例”在起作用
grid = [(round(f, 2), round(b, 2)) for f in np.arange(.30, .76, .05) for b in np.arange(.10, .61, .05) if .049 <= 1 - f - b <= .351]
df = pd.DataFrame(env.run(plan([(120 * f, 120 * b, 120 * (1 - f - b), 400, 1.0, dict(f=f, b=b)) for f, b in grid]), days(len(grid))))
df = df.dropna(subset=["f"])
print(df.pivot_table(index="b", columns="f", values="sold").iloc[::-1].fillna("").to_string())

# ② 挑峰：取卖得最多的格子，把它周围 0.05 以内的格子划给它（加权平均当中心），再挑下一个
left, centres = df.copy(), []
while len(left) and left["sold"].max() >= 0.3 * df["sold"].max():
    pk = left.loc[left["sold"].idxmax()]
    near = left[(abs(left.f - pk.f) <= .051) & (abs(left.b - pk.b) <= .051)]
    c = (np.average(near.f, weights=near.sold), np.average(near.b, weights=near.sold))
    if all(max(abs(c[0] - o[0]), abs(c[1] - o[1])) >= .08 for o in centres):    # 太近的是同一类人
        centres.append(c)
    left = left.drop(near.index)
print("比例中心：", [(round(float(f), 3), round(float(b), 3), round(float(1 - f - b), 3)) for f, b in centres])

# ③ 每类：质量扫描（1 元）、价格扫描（120 克），拟合两条 S 形曲线，在网格上挑利润最高的
M, P = list(range(50, 121, 10)), list(np.arange(1, 6.01, .5))
items = [(*(np.array([f, b, 1 - f - b]) * m), 400, 1.0, dict(k=k, m=m)) for k, (f, b) in enumerate(centres) for m in M]
items += [(*(np.array([f, b, 1 - f - b]) * 120), 400, p, dict(k=k, p=p)) for k, (f, b) in enumerate(centres) for p in P]
sc = pd.DataFrame(env.run(plan(items), days(len(items)))).dropna(subset=["k"])
cost = np.array([.004, .016, .003])                                 # 前面记录里原料价格的平均
up = lambda x, mu, sd, a: a * norm.cdf((x - mu) / sd)               # 质量门槛：P(门槛 ≤ m)
down = lambda x, mu, sd, a: a * norm.sf((x - mu) / sd)              # 最高价格：P(最高价 ≥ p)
offers = []
for k, (f, b) in enumerate(centres):
    sm = sc[(sc.k == k) & sc.m.notna()]; sp = sc[(sc.k == k) & sc.p.notna()]
    tm, _ = curve_fit(up, sm.m, sm.sold, p0=(80, 10, sm.sold.max()))
    tp, _ = curve_fit(down, sp.p, sp.sold, p0=(3, 1, sp.sold.max()))
    print(f"第 {k} 类：门槛 {tm[0]:.2f} ± {tm[1]:.2f}，最高价 {tp[0]:.3f} ± {tp[1]:.3f}，人数 {(tm[2] + tp[2]) / 2:.1f}")
    top = (tm[2] + tp[2]) / 2
    for m in range(50, 141):
        for p in np.arange(1, 7, .05):
            d = top * up(m, *tm[:2], 1) * down(p, *tp[:2], 1)        # 拟合后的两个筛子相乘
            offers.append(((p - m * np.dot([f, b, 1 - f - b], cost)) * d, k, m, round(p, 2), d))
offers.sort(reverse=True)
finalists = [offers[0]] + [o for o in offers if o[1] != offers[0][1]][:1]     # 最好的两类各出一个
print("候选（利润, 类, 克, 价格, 需求）：", [(round(float(o[0]), 1), o[1], o[2], float(o[3]), round(float(o[4]), 1)) for o in finalists])

# ④ 两个候选各试 5 个平日，比真实的平均盈亏（防止挑到噪声最大的那个点）
trial = [(*(np.array([*centres[k], 1 - sum(centres[k])]) * m), int(d * 1.3), p, dict(i=i))
         for i, (_, k, m, p, d) in enumerate(finalists) for _ in range(5)]
tr = pd.DataFrame(env.run(plan(trial), days(len(trial)))).dropna(subset=["i"])
print("试做的平均盈亏：", tr.groupby("i").pnl.mean().round(1).to_dict())
_, k, m, p, d = finalists[int(tr.groupby("i").pnl.mean().idxmax())]

# ⑤ 正式经营：每天按原料价格和平日/周末定烤多少（卖完的概率 = 成本 / 价格）
g = np.array([*centres[k], 1 - sum(centres[k])]) * m
def bake(unit, wkend):
    lam = d * (1.7 if wkend else 1.0)
    return int(lam + norm.ppf(1 - unit / p) * np.sqrt(lam)) if p > unit else 0
def my_strategy(state):
    n = bake(g @ [state["flour_cost"], state["butter_cost"], state["sugar_cost"]], weekend(state))
    return *g, n, p, dict(n=n)
for c in ([.004, .016, .003], [.004, .024, .003]):
    print(f"原料 {c}：平日烤 {bake(g @ c, False)}，周末烤 {bake(g @ c, True)}")
out = pd.DataFrame(env.run(my_strategy, 20000 - env.day))
print("正式经营每天平均盈亏：", round(out.pnl.mean(), 1), " 两万天合计：", round(sum(r["pnl"] for r in env.history)))

# 给 C++ 版用：把三段实验的数据存下来
df[["f", "b", "sold"]].to_csv("data/exam_ratio.csv", index=False)
sc[["k", "m", "p", "sold"]].to_csv("data/exam_curves.csv", index=False)
tr[["i", "pnl"]].to_csv("data/exam_trial.csv", index=False)
