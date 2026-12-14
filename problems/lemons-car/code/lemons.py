"""二手车成交价（第 224 题）：卖家知道 X，买家只知道 X ~ U[lo, hi]，车对买家值 1.5X。监管者定价 P，双方都愿意才成交。
纸笔结论：卖家只在 X ≤ P 时卖（逆向选择）；买家看到“卖家愿意卖”，车值 1.5 × E[X | X ≤ P]。
U[0, 100]：1.5 × P/2 = 0.75P < P，任何价格都不成交（P = 40 时买家只值 30）。
U[10, 100]（试驾后）：1.5 × (10 + P)/2 ≥ P ⇔ P ≤ 30，所以 10 < P ≤ 30 能成交，P = 30 成交最多。代码只用来核对。"""
from fractions import Fraction as F


def buyer_value(P, lo=0, hi=100, k=F(3, 2)):
    """卖家愿意卖（lo ≤ X ≤ P）时车对买家的期望价值。"""
    P = F(P)
    if P <= lo:
        return None
    top = min(P, F(hi))
    return k * (F(lo) + top) / 2


def trades(P, lo=0, hi=100, k=F(3, 2)):
    v = buyer_value(P, lo, hi, k)
    return v is not None and v >= P


def trade_prices(lo=0, hi=100, k=F(3, 2)):
    """能成交的整数价格。"""
    return [P for P in range(0, hi + 1) if trades(P, lo, hi, k)]


def surplus(P, lo=10, hi=100, k=F(3, 2)):
    """成交时的期望总剩余（每辆车）：P(成交) × E[(k − 1)X | 成交]。"""
    P = F(P)
    if not trades(P, lo, hi, k):
        return F(0)
    pr = (min(P, hi) - lo) / F(hi - lo)
    return pr * (k - 1) * (lo + min(P, hi)) / 2


# ---------- 拓展 ----------

def max_price_k(lo, k):
    """拓展 1：买家价值 kX、X ~ U[lo, hi] 时能成交的最高价格（k < 2）：k(lo + P)/2 ≥ P ⇔ P ≤ k·lo/(2 − k)。"""
    k = F(k)
    return k * lo / (2 - k)


def cond_mean_power(P, m):
    """拓展 2：X 在 [0, 100] 上密度和 x^m 成正比时，E[X | X ≤ P] = P(m + 1)/(m + 2)。"""
    return F(P) * (m + 1) / (m + 2)


def simulate_power(P, m, trials=400000, seed=4, hi=100.0):
    """拓展 2 的模拟：X = hi·U^(1/(m+1)) 的密度和 x^m 成正比；返回愿意卖的车对买家的平均价值 1.5·E[X | X ≤ P]。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    X = hi * rng.random(trials) ** (1 / (m + 1))
    sel = X[X <= P]
    return float(1.5 * sel.mean())
