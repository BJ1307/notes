"""第 229 题：买画前的验货权。

画价 50；真实价值 V = 200、90、50、5，概率 10%、20%、40%、30%。
合约：先看到 V，再决定要不要花 50 买。合约值 E[(V − 50)⁺] = 0.1 × 150 + 0.2 × 40 = 23。
不看直接买：E[V] − 50 = 59.5 − 50 = 9.5，所以“看一眼”多出来的价值是 23 − 9.5 = 13.5。
追问：看完以后还能把“买画权”卖给一个只知道分布的买家。
  - 天真的买家（不从“你想卖”里推断什么）愿付 9.5：你在 V = 50、5 时卖，合约值 15 + 8 + 0.7 × 9.5 = 29.65。
  - 理性的买家知道你只卖差的：E[V | 你卖] = 30.71 < 50，买画权一文不值；任何正价格都不成交，合约还是 23。
"""
from fractions import Fraction as F

VALUES = (200, 90, 50, 5)
PROBS = (F(1, 10), F(2, 10), F(4, 10), F(3, 10))
PRICE = 50


def contract_value(values=VALUES, probs=PROBS, price=PRICE):
    """看到 V 再决定：E[max(V − price, 0)]。"""
    return sum(p * max(v - price, 0) for v, p in zip(values, probs))


def blind_value(values=VALUES, probs=PROBS, price=PRICE):
    """不看直接买（或者不买）：max(E[V] − price, 0)。"""
    return max(sum(p * v for v, p in zip(values, probs)) - price, 0)


def resale_naive(values=VALUES, probs=PROBS, price=PRICE):
    """买家按无条件分布出价 b = 不看直接买的价值。你在 (V − price)⁺ < b 时卖。"""
    b = blind_value(values, probs, price)
    return sum(p * max(v - price, 0, b) for v, p in zip(values, probs)), b


def buyer_value(sell_set, values=VALUES, probs=PROBS, price=PRICE):
    """理性买家：已知你只在 V ∈ sell_set 时卖，买画权值 max(E[V | V ∈ sell_set] − price, 0)。"""
    mass = sum(p for v, p in zip(values, probs) if v in sell_set)
    if mass == 0:
        return None
    return max(sum(p * v for v, p in zip(values, probs) if v in sell_set) / mass - price, 0)


def rational_market(values=VALUES, probs=PROBS, price=PRICE):
    """对每个可能的报价 q：你会在 (V − price)⁺ < q 时卖；买家只在 buyer_value ≥ q 时买。
    返回 [(q 所在区间, 你会卖的 V, 买家愿付的上限, 能否成交)]。"""
    gains = sorted({max(v - price, 0) for v in values})
    rows = []
    cuts = gains + [max(gains) + 1]
    for lo, hi in zip(cuts, cuts[1:]):
        q = F(lo + hi, 2) if lo < hi else F(lo)
        sell = {v for v in values if max(v - price, 0) < q}
        bv = buyer_value(sell, values, probs, price)
        rows.append(((lo, hi), sorted(sell, reverse=True), bv, bv is not None and bv >= q))
    return rows


def conditional_mean(sell_set, values=VALUES, probs=PROBS):
    mass = sum(p for v, p in zip(values, probs) if v in sell_set)
    return sum(p * v for v, p in zip(values, probs) if v in sell_set) / mass


# ---------- 拓展 ----------

def info_value(price, values=VALUES, probs=PROBS):
    """拓展 1：信息的价值 E[max] − max(E) = E[(V − K)⁺] − (E[V] − K)⁺。"""
    return contract_value(values, probs, price) - blind_value(values, probs, price)


def put_value(price, values=VALUES, probs=PROBS):
    """E[(K − V)⁺]：看跌期权的价值。K 不超过 E[V] 时它等于信息的价值（看涨看跌平价）。"""
    return sum(p * max(price - v, 0) for v, p in zip(values, probs))


def partition_value(cells, values=VALUES, probs=PROBS, price=PRICE):
    """拓展 2：验货只告诉你 V 落在哪一组（cells 是若干个值的集合）。每组按条件均值决定买不买。"""
    tot = F(0)
    for cell in cells:
        mass = sum(p for v, p in zip(values, probs) if v in cell)
        if mass == 0:
            continue
        mean = sum(p * v for v, p in zip(values, probs) if v in cell) / mass
        tot += mass * max(mean - price, 0)
    return tot
