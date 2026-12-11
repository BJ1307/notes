"""第 103 题：最优下注额 √21 − 3；已经押了 1.50 美元的人和新来的人，边际上有什么不同。

记号：A 池里别人的钱 a、B 池 b、A 的真实胜率 p，不抽水。一个人押 x 在 A 上的期望净收益
E(x) = p·x·b/(a + x) − (1 − p)·x。
"""
from math import sqrt


def ev(x, a, b, p):
    """押 x 在 A 上的期望净收益（a 是 A 池里其他人的钱）。"""
    return p * x * b / (a + x) - (1 - p) * x


def fair_pool(b, p):
    """把 A 的价格推到真实胜率时 A 池的总额：u/(u + b) = p。"""
    return p * b / (1 - p)


def best_bet(a, b, p):
    """最优金额：最优的 A 池是起点 a 和公平点 p·b/(1 − p) 的几何平均。"""
    return max(sqrt(a * fair_pool(b, p)) - a, 0.0)


def best_ev(a, b, p):
    """最大期望 = (√(p·b) − √((1 − p)·a))²（最优金额为正时）。"""
    return (sqrt(p * b) - sqrt((1 - p) * a)) ** 2 if best_bet(a, b, p) > 0 else 0.0


def newcomer_marginal(pool_a, b, p):
    """还没下注的人，面对 A 池 pool_a，押一点点的每美元期望：p·b/pool_a − (1 − p)。"""
    return p * b / pool_a - (1 - p)


def dilution(x, pool_a, b, p):
    """已经押了 x 的人多押一点点时，他原有的 x 因为份额被稀释而损失的期望（每美元）：p·b·x/pool_a²。"""
    return p * b * x / pool_a ** 2


def holder_marginal(x, a, b, p):
    """已经押了 x 的人多押一点点的每美元期望 = E'(x) = 新人的边际 − 稀释 = p·a·b/(a + x)² − (1 − p)。"""
    return newcomer_marginal(a + x, b, p) - dilution(x, a + x, b, p)


def ev_after_entry(x, y, a, b, p):
    """已经押了 x 的人，在新人又押了 y 之后的期望（B 池不变，A 池多了 y）。"""
    return p * x * b / (a + x + y) - (1 - p) * x


def cournot(n, a, b, p):
    """n 个知道真实胜率的人同时下注、各自最大化自己的期望（对称纳什均衡）。

    第 i 个人的一阶条件 p·b·(a + X − x_i)/(a + X)² = 1 − p，对称时 x_i = X/n。令 u = a + X、c = (1 − p)/(p·b)：
    c·u² − (n − 1)/n·u − a/n = 0。返回 (每人金额, 合计金额, 每人期望, 合计期望, 押完后的价格)。
    """
    c = (1 - p) / (p * b)
    m = (n - 1) / n
    u = (m + sqrt(m * m + 4 * c * a / n)) / (2 * c)
    X = u - a
    each = p * (X / n) * b / u - (1 - p) * X / n
    return X / n, X, each, n * each, u / (u + b)
