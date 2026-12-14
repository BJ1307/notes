"""8 队世界杯合约：小组赛最后一轮 + 半决赛、决赛、季军赛。枚举所有结果，算每支球队合约的支付分布。

合约支付：冠军 100、亚军 75、季军 50、殿军 25、小组出局 0；另外每赢一场小组赛 +10（包括已经赢的）。
排名规则（2026 年世界杯）：积分 → 相互之间的比赛（积分、净胜球、进球）→ 全部小组赛净胜球 → 进球。
"""
from itertools import product
from math import exp

import numpy as np

TEAMS = ["Mexico", "South Korea", "Czechia", "South Africa", "Canada", "Switzerland", "Bosnia", "Qatar"]
CN = {"Mexico": "墨西哥", "South Korea": "韩国", "Czechia": "捷克", "South Africa": "南非",
      "Canada": "加拿大", "Switzerland": "瑞士", "Bosnia": "波黑", "Qatar": "卡塔尔"}
WINS = {"Mexico": 2, "South Korea": 1, "Czechia": 0, "South Africa": 0, "Canada": 1, "Switzerland": 1, "Bosnia": 0, "Qatar": 0}
LAST = [("Mexico", "Czechia"), ("South Korea", "South Africa"), ("Canada", "Switzerland"), ("Bosnia", "Qatar")]
PRIZE = {1: 100, 2: 75, 3: 50, 4: 25}
CZ_BEATS_SA_TIE = 0.75     # A 组唯一要比净胜球的情形（捷克、南非都赢、同积 4 分）：捷克多 1 个净胜球，约 3/4 排在前面


def sigma(x):
    return 1 / (1 + exp(-x))


def match_probs(a, b, r, draw=1 / 3):
    """小组赛：a 胜、平、负的概率。平局概率固定，其余按实力差分给两边。"""
    p = sigma(r.get(a, 0) - r.get(b, 0))
    return {"W": (1 - draw) * p, "D": draw, "L": (1 - draw) * (1 - p)}


def group_a(res):
    """A 组最后一轮的结果 → [(概率, 第一, 第二)]。res[0] 是墨西哥对捷克，res[1] 是韩国对南非（主队视角）。"""
    m, s = res
    # 墨西哥总是第一：赢或平就领先；输给捷克时和韩国最多同积 6 分，但相互之间墨西哥赢过韩国
    if m == "W" or m == "D":
        second = "South Korea" if s in ("W", "D") else "South Africa"
        return [(1.0, "Mexico", second)]
    if s == "W":            # 墨西哥 6、韩国 6（相互之间墨西哥赢）、捷克 4
        return [(1.0, "Mexico", "South Korea")]
    if s == "D":            # 捷克 4、韩国 4：相互之间韩国赢过捷克
        return [(1.0, "Mexico", "South Korea")]
    return [(CZ_BEATS_SA_TIE, "Mexico", "Czechia"), (1 - CZ_BEATS_SA_TIE, "Mexico", "South Africa")]


def group_b(res):
    """B 组：加拿大和瑞士一定出线；加拿大赢或平就是第一（平局时同积 5 分，相互之间也是平，比全部净胜球 6 比 3）。"""
    c, _ = res
    return [(1.0, "Canada", "Switzerland")] if c in ("W", "D") else [(1.0, "Switzerland", "Canada")]


def scenarios(r=None, draw=1 / 3):
    """枚举所有结果，返回 [(概率, 每队支付的 dict)]。r 是实力（对数几率），淘汰赛 a 胜 b 的概率 = sigma(r_a − r_b)。"""
    r = r or {}
    out = []
    probs = [match_probs(a, b, r, draw) for a, b in LAST]
    for res in product("WDL", repeat=4):
        p = np.prod([probs[i][res[i]] for i in range(4)])
        wins = dict(WINS)
        for (a, b), x in zip(LAST, res):
            if x == "W":
                wins[a] += 1
            elif x == "L":
                wins[b] += 1
        for pa, a1, a2 in group_a(res[:2]):
            for pb, b1, b2 in group_b(res[2:]):
                semis = [(a1, b2), (a2, b1)]
                for s1, s2, fin, third in product((0, 1), repeat=4):
                    w1, l1 = semis[0][s1], semis[0][1 - s1]
                    w2, l2 = semis[1][s2], semis[1][1 - s2]
                    q = (sigma(r.get(semis[0][0], 0) - r.get(semis[0][1], 0)) if s1 == 0 else sigma(r.get(semis[0][1], 0) - r.get(semis[0][0], 0)))
                    q *= (sigma(r.get(semis[1][0], 0) - r.get(semis[1][1], 0)) if s2 == 0 else sigma(r.get(semis[1][1], 0) - r.get(semis[1][0], 0)))
                    ch, ru = (w1, w2) if fin == 0 else (w2, w1)
                    q *= sigma(r.get(ch, 0) - r.get(ru, 0))
                    th, fo = (l1, l2) if third == 0 else (l2, l1)
                    q *= sigma(r.get(th, 0) - r.get(fo, 0))
                    pay = {t: 10 * wins[t] for t in TEAMS}
                    for t, place in ((ch, 1), (ru, 2), (th, 3), (fo, 4)):
                        pay[t] += PRIZE[place]
                    out.append((p * pa * pb * q, pay, res, (a1, a2, b1, b2), (ch, ru, th, fo)))
    return out


def values(r=None, draw=1 / 3):
    """每支球队合约的公平价值（期望支付）。"""
    v = {t: 0.0 for t in TEAMS}
    for p, pay, *_ in scenarios(r, draw):
        for t in TEAMS:
            v[t] += p * pay[t]
    return v


def place_probs(r=None, draw=1 / 3):
    """每队拿第 1、2、3、4 名和小组出局的概率。"""
    pr = {t: np.zeros(5) for t in TEAMS}
    for p, pay, res, q, fin in scenarios(r, draw):
        for k, t in enumerate(fin):
            pr[t][k] += p
    for t in TEAMS:
        pr[t][4] = 1 - pr[t][:4].sum()
    return pr


def conditional(team, r=None, draw=1 / 3):
    """按 team 自己最后一场的胜、平、负，以及同组另一场的结果，分别算 team 的期望支付。"""
    gi = 0 if team in ("Mexico", "South Korea", "Czechia", "South Africa") else 2
    own = next(i for i, (a, b) in enumerate(LAST) if team in (a, b))
    other = gi + 1 if own == gi else gi
    side = 0 if LAST[own][0] == team else 1
    flip = {"W": "L", "L": "W", "D": "D"}
    tab = {}
    for x, y in product("WDL", repeat=2):
        num = den = 0.0
        for p, pay, res, *_ in scenarios(r, draw):
            mine = res[own] if side == 0 else flip[res[own]]
            if mine == x and res[other] == y:
                num += p * pay[team]; den += p
        tab[(x, y)] = num / den
    return tab


def pnl(position, prices, r=None, draw=1 / 3):
    """持仓 position[team] = 份数（正为多、负为空），成交均价 prices[team]：返回 (概率, 盈亏) 的数组。"""
    out = []
    for p, pay, res, q, fin in scenarios(r, draw):
        out.append((p, sum(n * (pay[t] - prices[t]) for t, n in position.items())))
    return np.array(out)


def host_boost(target=174.5, lo=0.0, hi=2.0):
    """给墨西哥、加拿大同样的实力加成 δ，使两队价值之和等于 target（友好做市商的中间价）。"""
    for _ in range(50):
        mid = (lo + hi) / 2
        v = values({"Mexico": mid, "Canada": mid})
        if v["Mexico"] + v["Canada"] < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def quote(fair, inventory=0.0, skew=1.0):
    """报价：中点 = 公平价值 − skew × 持仓（空头时往上挪，多头时往下挪）；中点 < 15 价差 2，否则 4。"""
    mid = fair - skew * inventory
    half = 1.0 if mid < 15 else 2.0
    return round(mid - half, 2), round(mid + half, 2)


def client_flow(fair0, lots, info_step=0.0, skew=1.0):
    """客户连续在我们的卖价买入 lots 份：每成交一份，持仓 −1；知情时公平价值再上调 info_step。
    返回每一笔的 (成交价, 成交后的买价, 卖价, 成交后的公平价值)。"""
    fair, inv, rows = fair0, 0, []
    for _ in range(lots):
        bid, ask = quote(fair, inv, skew)
        inv -= 1
        fair += info_step
        rows.append((ask,) + quote(fair, inv, skew) + (fair,))
    return rows


# ---------- 净胜球的假设和拓展 ----------

def margin_pmf(kmax=80):
    """赢球时净胜几个球的假设分布：净胜 k 球的概率 2^-k（k = 1, 2, ...）。"""
    return {k: 0.5 ** k for k in range(1, kmax + 1)}


def _ahead(diff):
    """比较两队的净胜球差 diff：领先算 1，相同（再比进球）按一半算，落后算 0。"""
    return 1.0 if diff > 0 else 0.5 if diff == 0 else 0.0


def czechia_ahead():
    """A 组捷克、南非都赢、同积 4 分：捷克赢墨西哥 a 球、南非赢韩国 b 球，净胜球 a − 1 对 b − 2。"""
    pm = margin_pmf()
    return sum(pa * pb * _ahead((a - 1) - (b - 2)) for a, pa in pm.items() for b, pb in pm.items())


def b_upset():
    """拓展 1：瑞士赢加拿大 m 球、波黑赢卡塔尔 n 球（这一组合的概率 1/9）时，加拿大和波黑同积 4 分、
    相互之间 1:1，比全部净胜球 6 − m 对 n − 3。返回波黑出线的概率；卡塔尔挤掉瑞士的概率一样。"""
    pm = margin_pmf()
    return sum(pa * pb * _ahead((n - 3) - (6 - m)) for m, pa in pm.items() for n, pb in pm.items()) / 9
