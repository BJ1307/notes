"""模式和它的反转：等待时间的完整分布相同；尾部求和公式 E[X] = Σ P(X > m)。只用来核对页面里的推导。"""
from fractions import Fraction as F
from itertools import product


def avoid_count_brute(w, m):
    """长度 m、不含 w 的 H/T 串有几个（逐个枚举）。"""
    return sum(1 for t in product("HT", repeat=m) if w not in "".join(t))


def avoid_counts(w, mmax):
    """同一个数用状态递推：a_m = 长度 m 的路径在自动机里从未到达“已匹配整个 w”的个数。"""
    L = len(w)

    def step(s, c):
        x = w[:s] + c
        for k in range(min(len(x), L), -1, -1):
            if x.endswith(w[:k]):
                return k
        return 0

    cnt = {0: 1}
    out = [1]
    for _ in range(mmax):
        new = {}
        for s, v in cnt.items():
            for c in "HT":
                n = step(s, c)
                if n < L:
                    new[n] = new.get(n, 0) + v
        cnt = new
        out.append(sum(cnt.values()))
    return out


def survival(w, mmax):
    """P(T_w > m) = a_m / 2^m，m = 0..mmax。"""
    return [F(a, 2 ** m) for m, a in enumerate(avoid_counts(w, mmax))]


def pmf(w, mmax):
    s = survival(w, mmax)
    return [s[m - 1] - s[m] for m in range(1, mmax + 1)]


def tail_sum_expectation(w, mmax=400):
    return float(sum(survival(w, mmax)))


def overlaps(w):
    return [k for k in range(1, len(w) + 1) if w[:k] == w[-k:]]


def race(a, b):
    """Penney 游戏：a 比 b 先出现的概率（在两个模式的联合自动机上解线性方程，用迭代求不动点）。"""
    L = max(len(a), len(b))
    states = {""}
    frontier = [""]
    trans = {}
    while frontier:
        s = frontier.pop()
        trans[s] = []
        for c in "HT":
            x = (s + c)
            if x.endswith(a) or x.endswith(b):
                trans[s].append(x)
                continue
            # 只保留可能成为 a 或 b 开头的最长后缀
            k = max(k for k in range(0, min(len(x), L) + 1) if a.startswith(x[len(x) - k:]) or b.startswith(x[len(x) - k:]))
            y = x[len(x) - k:]
            trans[s].append(y)
            if y not in states:
                states.add(y)
                frontier.append(y)
    p = {s: 0.0 for s in trans}
    for _ in range(5000):
        for s in trans:
            v = 0.0
            for y in trans[s]:
                if y.endswith(a) and len(y) >= len(a) and y not in trans:
                    v += 0.5
                elif y in trans:
                    v += 0.5 * p[y]
            p[s] = v
    return p[""]
