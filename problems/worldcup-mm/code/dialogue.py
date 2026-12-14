"""第二页（逐问对话）用到的小工具：面试官给出各场胜率时的估值、老同分规则、持仓的最坏结果、组合报价的一致性。"""
from itertools import product

import numpy as np

import worldcup as W

SEMI = (100 + 75 + 50 + 25) / 4          # 等强时进四强的期望名次奖励 62.5


def values_probs(probs):
    """面试官给出最后四场的 (胜, 平, 负) 概率（按 W.LAST 的顺序、主队视角），淘汰赛仍按等强。
    返回 (公平价值, 出线概率)。"""
    val = {t: 10.0 * W.WINS[t] for t in W.TEAMS}
    qual = {t: 0.0 for t in W.TEAMS}
    for res in product("WDL", repeat=4):
        p = np.prod([probs[i]["WDL".index(res[i])] for i in range(4)])
        for (a, b), x in zip(W.LAST, res):
            if x == "W":
                val[a] += 10 * p
            elif x == "L":
                val[b] += 10 * p
        for pa, a1, a2 in W.group_a(res[:2]):
            for pb, b1, b2 in W.group_b(res[2:]):
                for t in (a1, a2, b1, b2):
                    qual[t] += p * pa * pb
    for t in W.TEAMS:
        val[t] += SEMI * qual[t]
    return val, qual


def margin_pmf(kmax=12):
    """赢球的净胜球：赢 1 球 1/2、2 球 1/4、3 球 1/8……"""
    return {k: 0.5 ** k for k in range(1, kmax + 1)}


def group_a_old_rule():
    """老规则（先比全部净胜球、再比相互之间）下 A 组第二名的概率。进球数相同时各算一半。
    已赛净胜球：墨西哥 +3、韩国 0、捷克 −1、南非 −2；已赛相互之间：墨西哥赢韩国、韩国赢捷克、捷克平南非。"""
    gd0 = {"Mexico": 3, "South Korea": 0, "Czechia": -1, "South Africa": -2}
    pts0 = {"Mexico": 6, "South Korea": 3, "Czechia": 1, "South Africa": 1}
    M = margin_pmf()
    second = {t: 0.0 for t in gd0}
    first = {t: 0.0 for t in gd0}
    for r1, r2 in product("WDL", repeat=2):
        for m1, p1 in (M.items() if r1 != "D" else [(0, 1.0)]):
            for m2, p2 in (M.items() if r2 != "D" else [(0, 1.0)]):
                p = (1 / 9) * p1 * p2
                pts, gd = dict(pts0), dict(gd0)
                for (a, b), r, m in ((("Mexico", "Czechia"), r1, m1), (("South Korea", "South Africa"), r2, m2)):
                    if r == "W":
                        pts[a] += 3; gd[a] += m; gd[b] -= m
                    elif r == "L":
                        pts[b] += 3; gd[b] += m; gd[a] -= m
                    else:
                        pts[a] += 1; pts[b] += 1
                # 积分、净胜球排序；完全相同时按一半（用很小的随机扰动的平均：这里直接枚举两种顺序）
                teams = sorted(gd0, key=lambda t: (-pts[t], -gd[t]))
                ties = [(i, i + 1) for i in range(3) if (pts[teams[i]], gd[teams[i]]) == (pts[teams[i + 1]], gd[teams[i + 1]])]
                if not ties:
                    first[teams[0]] += p; second[teams[1]] += p
                else:                     # 只处理一处并列（概率很小的情形足够准确）
                    i, j = ties[0]
                    for order in ((i, j), (j, i)):
                        tt = list(teams); tt[i], tt[j] = teams[order[0]], teams[order[1]]
                        first[tt[0]] += p / 2; second[tt[1]] += p / 2
    return first, second


def worst_outcomes(position, prices, r=None, k=4):
    """持仓在哪些四强名次下亏得最多：按名次合并，返回 (这种名次下最坏的盈亏, 期望盈亏, 这种名次的概率, 名次)。"""
    agg = {}
    for p, pay, res, q, fin in W.scenarios(r):
        x = sum(n * (pay[t] - prices[t]) for t, n in position.items())
        lo, s, pp = agg.get(fin, (1e18, 0.0, 0.0))
        agg[fin] = (min(lo, x), s + p * x, pp + p)
    out = [(lo, s / pp, pp, fin) for fin, (lo, s, pp) in agg.items()]
    out.sort(key=lambda t: t[1])
    return out[:k]


def basket_arbitrage(single_quotes, members, basket_bid, basket_ask):
    """单队报价和组合报价是否能被套利：
    别人在我们这里买齐成分（付我们的卖价之和），再按组合买价卖给对方 → 利润 basket_bid − Σ卖价；
    别人从对方买组合（付组合卖价），再在我们的买价把成分卖给我们 → 利润 Σ买价 − basket_ask。"""
    s_bid = sum(single_quotes[t][0] for t in members)
    s_ask = sum(single_quotes[t][1] for t in members)
    return dict(sum_bid=s_bid, sum_ask=s_ask, buy_ours_sell_basket=basket_bid - s_ask, buy_basket_sell_ours=s_bid - basket_ask)


# ---------------- 拓展 ----------------

def bayes_after_buys(lo, hi, alpha, n):
    """真实价值只有 lo、hi 两种，各一半。客户里知情者占 alpha：知情者只在 hi 时买；
    不知情者不管价值，一半概率买。连续 n 次买入以后的条件期望（Glosten–Milgrom 的两点版本）。"""
    L = (1 + alpha) / (1 - alpha)                 # 每次买入的似然比 P(买 | hi) / P(买 | lo)
    p = L ** n / (1 + L ** n)
    return lo + (hi - lo) * p


NA, ASIA = ("Mexico", "Canada"), ("South Korea", "Qatar")
NA_Q, ASIA_Q = (174, 175), (55, 56)


def _hedge_arrays(position, prices, r):
    sc = W.scenarios(r)
    prob = np.array([s[0] for s in sc])
    base = np.array([sum(n * (s[1][t] - prices[t]) for t, n in position.items()) for s in sc])
    na = np.array([sum(s[1][t] for t in NA) for s in sc])
    asia = np.array([sum(s[1][t] for t in ASIA) for s in sc])
    return prob, base, na, asia


def hedge_stats(position, prices, r, n_na, n_asia):
    """在友好做市商那里买 n_na 份北美（负数是卖）、n_asia 份亚洲以后，持仓的 (期望, 标准差, 最坏)。"""
    prob, base, na, asia = _hedge_arrays(position, prices, r)
    x = base + n_na * (na - (NA_Q[1] if n_na > 0 else NA_Q[0])) + n_asia * (asia - (ASIA_Q[1] if n_asia > 0 else ASIA_Q[0]))
    m = (prob * x).sum()
    return m, np.sqrt((prob * (x - m) ** 2).sum()), x.min()


def min_var_hedge(position, prices, r):
    """不限数量时，让持仓方差最小的北美、亚洲份数（两个回归系数取负号）。"""
    prob, base, na, asia = _hedge_arrays(position, prices, r)
    mean = lambda a: (prob * a).sum()
    cov = lambda a, b: mean((a - mean(a)) * (b - mean(b)))
    S = np.array([[cov(na, na), cov(na, asia)], [cov(asia, na), cov(asia, asia)]])
    c = np.array([cov(base, na), cov(base, asia)])
    return -np.linalg.solve(S, c)
