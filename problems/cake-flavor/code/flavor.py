"""吃蛋糕判断口味（第 208 题）：N 个蛋糕里 M 个是多数口味、m 个是少数口味，不知道哪种是多数（各 1/2）。
吃一个才知道它的口味；随时停下指定一种口味，剩下的每个该口味蛋糕奖励 10 美元。
纸笔结论：10 个（9:1）时吃 1 个，指定它的口味，期望 72 美元。比例 9:1 时，后验只取决于两种口味吃到的个数之差 d：
odds = 9^d（近似），所以规则是“某种口味领先 D 个就停、指定它”；D 随 N 增长：100 个 D = 2，1000 个 D = 3，
10 万个 D = 6。代码只用来核对（精确的超几何似然 + 动态规划）。"""
from functools import lru_cache
from math import exp, lgamma, log


def _lc(n, k):
    if k < 0 or k > n:
        return float("-inf")
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def solve(M, m, cap=120):
    """返回 (V, post)：V(a, b) = (期望奖励的蛋糕数, 动作)，a、b 是已经吃掉的口味 X、口味 Y 的个数。"""
    N = M + m

    @lru_cache(maxsize=None)
    def post(a, b):
        """P(X 是多数 | 吃了 a 个 X、b 个 Y)；局面不可能时返回 None。"""
        lx = _lc(M, a) + _lc(m, b)
        ly = _lc(m, a) + _lc(M, b)
        if lx == float("-inf") and ly == float("-inf"):
            return None
        if lx == float("-inf"):
            return 0.0
        if ly == float("-inf"):
            return 1.0
        z = ly - lx
        return 0.0 if z > 700 else 1 / (1 + exp(z))

    @lru_cache(maxsize=None)
    def V(a, b):
        p = post(a, b)
        sx = p * (M - a) + (1 - p) * (m - a)          # 指定 X：剩下的 X 的期望个数
        sy = p * (m - b) + (1 - p) * (M - b)
        stop = max(sx, sy)
        if a + b >= N or a + b >= cap:
            return stop, "stop"
        px = sx / (N - a - b)                          # 下一个是 X 的概率
        go = 0.0
        if px > 0:
            go += px * V(a + 1, b)[0]
        if px < 1:
            go += (1 - px) * V(a, b + 1)[0]
        return (go, "eat") if go > stop + 1e-12 else (stop, "stop")

    return V, post


def summary(M, m):
    """(期望奖金（美元）, 平均吃几个, 停的领先数 D)。"""
    V, post = solve(M, m)
    N = M + m

    @lru_cache(maxsize=None)
    def E(a, b):
        if V(a, b)[1] == "stop":
            return 0.0
        p = post(a, b)
        px = (p * (M - a) + (1 - p) * (m - a)) / (N - a - b)
        r = 1.0
        if px > 0:
            r += px * E(a + 1, b)
        if px < 1:
            r += (1 - px) * E(a, b + 1)
        return r

    D = next(a for a in range(1, M + 1) if V(a, 0)[1] == "stop")
    return 10 * V(0, 0)[0], E(0, 0), D


def sprt_cost(N, D, ratio=9):
    """考场近似（只比较“多吃的成本”和“指定错的损失”，单位：蛋糕）：
    领先 D 停时，平均吃约 D/0.8 个（每吃一个，领先数平均 +0.8），大约 0.9 的蛋糕是多数口味；
    指定错的概率约 1/(1 + 9^D)，错了少拿约 0.8N 个。"""
    eaten = D / 0.8
    err = 1 / (1 + ratio ** D)
    return 0.9 * eaten + err * 0.8 * N


# ---------- 核对和拓展 ----------

def stop_leads(M, m, cap=120):
    """从 (0, 0) 出发、按最优策略能走到的所有停的局面，返回它们的领先数 |a − b| 的集合。"""
    V, post = solve(M, m, cap)
    seen, out, todo = set(), set(), [(0, 0)]
    while todo:
        a, b = todo.pop()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if V(a, b)[1] == "stop":
            out.add(abs(a - b))
            continue
        todo += [(a + 1, b), (a, b + 1)]
    return out


def walk(D, p=0.9):
    """拓展里的手算公式（有放回近似）：领先数每步以 p 加 1、以 1 − p 减 1，从 0 出发到 ±D 停。
    返回 (指错的概率, 平均步数)。"""
    r = (1 - p) / p
    err = r ** D / (1 + r ** D)                       # 先到 −D 的概率 = 1/(1 + (p/(1−p))^D)
    steps = D * (1 - 2 * err) / (2 * p - 1)           # Wald 等式：E[终点] = (2p − 1) E[步数]
    return err, steps


def fixed_n(M, m, n):
    """拓展 2：事先定好吃 n 个、吃完按后验指定，期望奖励的蛋糕数（精确超几何）。"""
    V, post = solve(M, m, cap=10 ** 9)
    from math import comb
    N = M + m
    tot = 0.0
    for a in range(n + 1):
        b = n - a
        # 两种情况各 1/2：X 是多数，或 Y 是多数
        p1 = comb(M, a) * comb(m, b) / comb(N, n)
        p2 = comb(m, a) * comb(M, b) / comb(N, n)
        pr = 0.5 * (p1 + p2)
        if pr == 0:
            continue
        p = post(a, b)
        sx = p * (M - a) + (1 - p) * (m - a)
        sy = p * (m - b) + (1 - p) * (M - b)
        tot += pr * max(sx, sy)
    return tot


def lead_dist(M, m, cap=120):
    """按最优策略走，停下时领先数的分布 {领先数: 概率}，以及平均吃几个、期望奖金（美元）。"""
    from collections import defaultdict
    V, post = solve(M, m, cap)
    N = M + m
    prob = {(0, 0): 1.0}
    dist = defaultdict(float)
    eaten = 0.0
    for k in range(0, min(N, cap) + 1):
        layer = [(a, k - a) for a in range(k + 1) if (a, k - a) in prob]
        for a, b in layer:
            pr = prob.pop((a, b))
            if V(a, b)[1] == "stop":
                dist[abs(a - b)] += pr
                eaten += pr * (a + b)
                continue
            p = post(a, b)
            px = (p * (M - a) + (1 - p) * (m - a)) / (N - a - b)
            if px > 0:
                prob[(a + 1, b)] = prob.get((a + 1, b), 0.0) + pr * px
            if px < 1:
                prob[(a, b + 1)] = prob.get((a, b + 1), 0.0) + pr * (1 - px)
    return dict(dist), eaten, 10 * V(0, 0)[0]
