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
