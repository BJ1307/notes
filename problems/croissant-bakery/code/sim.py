"""重构的面包店模拟器（原题 notebook 里的引擎拿不到，这里按题面造一个）。

题面给的规则全部照做：
- 1000 个吃可颂的人，每天不是每个人都来，周末来的人多；每人每天最多买 1 个。
- 每个人有三样偏好：最小质量（低于它不买）、最高价格（高于它不买）、面粉/黄油/糖的比例（离得太远不买）。
  偏好每天有小的随机波动，但长期稳定。
- 每天的原料价格（每克）波动明显；原料每天按需自动买，不结转，没卖掉的可颂作废。
- 当天的盈亏 = 售价 × 卖出数 − 每个的原料成本 × 烤的数量。你只能看到原料价格、卖出数和盈亏。

题面没说、这里自己定的部分（藏起来，策略不能看）：
- 三类顾客：经典 500 人、重黄油 300 人、甜口 200 人；每类的比例中心、最小质量、最高价格不同。
- 比例的距离用三种原料占比差的最大值；每人能容忍 0.04 到 0.09。
- 原料价格是对数 AR(1)：每天的对数变化标准差约 0.13，长期在均值附近。
"""
import datetime as dt

import numpy as np
from scipy.stats import norm

START = dt.date(2025, 1, 6)                     # 星期一
TYPES = [  # 名字、人数、比例中心（面粉, 黄油, 糖）、最小质量 均值/标准差（克）、最高价格 均值/标准差（元）、平时来店概率
    dict(name="经典", n=500, ratio=(0.55, 0.35, 0.10), thr=(75, 8), wtp=(3.2, 0.6), visit=0.30),
    dict(name="重黄油", n=300, ratio=(0.42, 0.48, 0.10), thr=(90, 8), wtp=(5.0, 0.9), visit=0.25),
    dict(name="甜口", n=200, ratio=(0.50, 0.25, 0.25), thr=(65, 7), wtp=(2.6, 0.5), visit=0.35),
]
WEEKEND = 1.7                                    # 周末来店的概率乘 1.7
COST_MEAN = np.array([0.004, 0.016, 0.003])      # 每克：面粉、黄油、糖
COST_SD = np.array([0.15, 0.25, 0.20])           # 对数价格的长期标准差
COST_PHI = 0.85
DAY_NOISE = 0.05                                 # 每天质量门槛、最高价格的对数波动
RATIO_NOISE = 0.006                              # 每天比例偏好的波动


class Bakery:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.rng = np.random.default_rng(seed + 1000)
        kinds, pref, tol, thr, wtp, visit = [], [], [], [], [], []
        for k, t in enumerate(TYPES):
            n = t["n"]
            kinds += [k] * n
            r = np.array(t["ratio"]) + rng.normal(0, 0.015, (n, 3))
            r = np.clip(r, 0.01, None); r /= r.sum(axis=1, keepdims=True)
            pref.append(r)
            tol.append(rng.uniform(0.04, 0.09, n))
            thr.append(rng.normal(*t["thr"], n))
            wtp.append(np.maximum(0.5, rng.normal(*t["wtp"], n)))
            visit.append(np.clip(rng.normal(t["visit"], 0.08, n), 0.02, 0.9))
        self.kind = np.array(kinds); self.pref = np.vstack(pref); self.tol = np.concatenate(tol)
        self.thr = np.concatenate(thr); self.wtp = np.concatenate(wtp); self.visit = np.concatenate(visit)
        self.day = 0
        self.logc = np.zeros(3)
        self.history = []

    # ---------- 每天的原料价格 ----------
    def _next_costs(self):
        eps = self.rng.normal(0, COST_SD * np.sqrt(1 - COST_PHI ** 2))
        self.logc = COST_PHI * self.logc + eps
        return COST_MEAN * np.exp(self.logc - COST_SD ** 2 / 2)

    def date(self, d=None):
        return START + dt.timedelta(days=self.day if d is None else d)

    def run(self, strategy, n_days):
        """按策略跑 n_days 天，返回这几天的记录（list of dict）。"""
        out = []
        for _ in range(n_days):
            costs = self._next_costs()
            date = self.date()
            state = dict(date=date, flour_cost=costs[0], butter_cost=costs[1], sugar_cost=costs[2])
            res = strategy(state)
            flour, butter, sugar, n_bake, price = (float(v) for v in res[:5])
            log = res[5] if len(res) > 5 and res[5] else {}
            n_bake = int(max(0, round(n_bake)))
            sold = self._sell(np.array([flour, butter, sugar]), price, date)
            sold = min(sold, n_bake)
            unit = flour * costs[0] + butter * costs[1] + sugar * costs[2]
            pnl = price * sold - unit * n_bake
            rec = dict(date=date, flour_cost=costs[0], butter_cost=costs[1], sugar_cost=costs[2],
                       sold=sold, pnl=pnl, **log)
            out.append(rec); self.history.append(rec)
            self.day += 1
        return out

    def _sell(self, grams, price, date):
        mass = grams.sum()
        if mass <= 0:
            return 0
        r = grams / mass
        weekend = date.weekday() >= 5
        p_visit = np.clip(self.visit * (WEEKEND if weekend else 1.0), 0, 1)
        came = self.rng.random(len(p_visit)) < p_visit
        thr = self.thr * np.exp(self.rng.normal(0, DAY_NOISE, len(p_visit)))
        wtp = self.wtp * np.exp(self.rng.normal(0, DAY_NOISE, len(p_visit)))
        pref = self.pref + self.rng.normal(0, RATIO_NOISE, self.pref.shape)
        ok_ratio = np.abs(pref - r).max(axis=1) <= self.tol
        buy = came & (mass >= thr) & (price <= wtp) & ok_ratio
        return int(buy.sum())

    # ---------- 上帝视角：期望需求（只用来评估，策略看不到） ----------
    def expected_demand(self, grams, price, weekend=False):
        grams = np.asarray(grams, float); mass = grams.sum(); r = grams / mass
        p_visit = np.clip(self.visit * (WEEKEND if weekend else 1.0), 0, 1)
        p_thr = norm.cdf(np.log(mass / self.thr) / DAY_NOISE)
        p_wtp = norm.cdf(np.log(self.wtp / price) / DAY_NOISE)
        # 比例：每个分量独立加噪声，三个分量都在容忍度以内
        d = r - self.pref
        z = (self.tol[:, None] - d) / RATIO_NOISE, (-self.tol[:, None] - d) / RATIO_NOISE
        p_ratio = np.prod(norm.cdf(z[0]) - norm.cdf(z[1]), axis=1)
        return float((p_visit * p_thr * p_wtp * p_ratio).sum())


def unit_cost(grams, costs):
    return float(np.dot(grams, costs))
