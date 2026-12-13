"""五人 app：每次最多 5 个人把手指放上去，app 在这些人里均匀选一个。

把 app 当成唯一的随机源：k 个人参加（2 ≤ k ≤ 5）就是一个 k 面的公平骰子，选出的是谁只用来当“掷出了几”。
目标：从 n 个人里公平地选 1 个，每人概率 1/n，用 app 的次数（期望）尽量少。

策略写成一棵树：
    ("leaf", j)        选中第 j 个人（0 起算）
    ("restart",)       从头再来
    ("use", [c1, ..., ck])   用一次 app，k 个人参加，均匀走到 k 个孩子之一
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement as cwr
import random

KS = (2, 3, 4, 5)


def L(j):
    return ("leaf", j)


RESTART = ("restart",)


def use(*children):
    return ("use", list(children))


def evaluate(tree, n):
    """精确算：每个人被选中的概率、期望用几次 app（“从头再来”按几何级数处理）。"""
    def go(t):
        # 返回 (直接选中每人的概率, 走到“重来”的概率, 到结束或重来之前的期望次数)
        if t[0] == "leaf":
            p = [F(0)] * n
            p[t[1]] = F(1)
            return p, F(0), F(0)
        if t[0] == "restart":
            return [F(0)] * n, F(1), F(0)
        kids = t[1]
        k = len(kids)
        p, a, c = [F(0)] * n, F(0), F(1)
        for kid in kids:
            pk, ak, ck = go(kid)
            p = [x + y / k for x, y in zip(p, pk)]
            a += ak / k
            c += ck / k
        return p, a, c
    p, a, c = go(tree)
    return [x / (1 - a) for x in p], c / (1 - a)


def max_k(tree):
    """树里一次最多用了几个人（检查不超过 5）。"""
    if tree[0] != "use":
        return 0
    return max([len(tree[1])] + [max_k(c) for c in tree[1]])


# ---------- 第 1 问：6 个人 ----------
def six():
    """先 2 人（分成 0–2 和 3–5 两组），再在选中的组里 3 人。"""
    return use(use(L(0), L(1), L(2)), use(L(3), L(4), L(5)))


# ---------- 第 2 问：7 个人 ----------
def seven_grid():
    """先 3 人、再 5 人：15 种等可能的结果，每人 2 种，剩 1 种重来。期望 15/7。"""
    cells = [L(j % 7) for j in range(14)] + [RESTART]      # 1..5 / 6 7 1 2 3 / 4 5 6 7 重来：同一次里没有重复的人
    return use(use(*cells[0:5]), use(*cells[5:10]), use(*cells[10:15]))


def seven_async():
    """不同分支用不同人数：期望 824/399 ≈ 2.0652。

    第 1 次 5 人。结果是 1–3 时第 2 次用 2 人（6 个 1/10），结果是 4–5 时用 5 人（10 个 1/25）。
    前 6 人各拿一个 1/10 和一个 1/25（0.14），第 7 人拿三个 1/25（0.12），剩一个 1/25 叫 R。
    R 里：4 人，两格给第 7 人；另外两格各再用 4 人，16 格里第 7 人 1 格、前 6 人各 1 格、最后 1 格重来。
    """
    X = use(L(6), L(0), L(1), L(2))
    Y = use(L(3), L(4), L(5), RESTART)
    R = use(L(6), L(6), X, Y)
    return use(use(L(0), L(1)), use(L(2), L(3)), use(L(4), L(5)),
               use(L(0), L(1), L(2), L(3), L(4)), use(L(5), L(6), L(6), L(6), R))


def seven_best():
    """电脑搜索找到的更好的一棵：期望 12376/5999 ≈ 2.0630。

    第 1 次 5 人；第 2 次分别用 2、2、3、3、5 人。前 4 人各拿 1/10 + 1/25，后 3 人各拿两个 1/15，剩一个 1/25。
    剩下的那一格里再用 5 人、3 人……最后剩下的需求正好又是“7 人均分”，从头再来。
    """
    Rlast = use(L(6), L(6), use(L(6), L(0), L(1), L(2)), use(L(3), L(4), L(5), RESTART))
    REM = use(L(3), use(L(4), L(5)), Rlast)
    R2 = use(L(4), L(5), L(6), use(L(0), L(1), L(2)), REM)
    return use(use(L(0), L(1)), use(L(2), L(3)), use(L(4), L(5), L(6)), use(L(4), L(5), L(6)),
               use(L(0), L(1), L(2), L(3), R2))


def grid_dp(n=7, ks=KS, iters=500):
    """“同一轮所有分支用同样人数”的策略（网格策略）的最优值。

    手里有 r 种等可能的结果（还没分出去）。再用一次 k 人：变成 r·k 种；能分给 n 个人的有 n·⌊rk/n⌋ 种，
    剩下 rk mod n 种继续。f(r) = min_k [1 + (剩下的比例) · f(剩下)]。返回 (f(1) 的精确分数, 每个 r 的最优 k)。
    """
    f = [0.0] * n
    for _ in range(iters):
        g = [0.0] * n
        for r in range(1, n):
            g[r] = min(1 + ((r * k) % n / (r * k) if r * k >= n else 1) * f[(r * k) % n if r * k >= n else r * k]
                       for k in ks)
        f = g
    pol = {}
    for r in range(1, n):
        vals = {k: 1 + ((r * k) % n / (r * k) if r * k >= n else 1) * f[(r * k) % n if r * k >= n else r * k] for k in ks}
        pol[r] = min(vals, key=lambda k: (round(vals[k], 12), k))
    # 按这个策略精确解线性方程：f(r) = 1 + c_r f(s_r)
    exact = {0: F(0)}
    def solve(r, seen=()):
        if r in exact:
            return exact[r]
        k = pol[r]
        m = r * k
        s, c = (m % n, F(m % n, m)) if m >= n else (m, F(1))
        if s in seen or s == r:
            # 环：沿着环把 f 写成 f(r) = A + B f(r)
            chain, cur, A, B = [r], s, F(1), c
            while cur != r:
                kk = pol[cur]; mm = cur * kk
                nxt, cc = (mm % n, F(mm % n, mm)) if mm >= n else (mm, F(1))
                A += B
                B *= cc
                cur = nxt
            exact[r] = A / (1 - B)
            return exact[r]
        exact[r] = 1 + c * solve(s, seen + (r,))
        return exact[r]
    return solve(1), pol


def bounded_impossible(n, ks=KS):
    """有限次（不管多少次）能不能做到恰好 1/n：每个结局的概率都是 1/(k1 k2 ...)，分母只含 ks 的质因数。"""
    primes = {p for k in ks for p in range(2, k + 1) if k % p == 0 and all(p % q for q in range(2, p))}
    m = n
    for p in primes:
        while m % p == 0:
            m //= p
    return m != 1


def two_use_unresolved(n=7, ks=KS, below=F(7, 100)):
    """穷举所有“最多用两次 app”的树，每人最多分到 1/n，列出两次以后还没分出去的概率 u（只列 u < below 的）。

    返回 {u: {(第一次人数, 各分支人数（0 表示这个分支不再用 app）, 每人还差多少（排序）)}}。
    """
    cap = F(1, n)
    res = {}
    for k1 in ks:
        for types in cwr((0,) + tuple(ks), k1):
            leaves = {}
            for t in types:
                s = F(1, k1) if t == 0 else F(1, k1 * t)
                leaves[s] = leaves.get(s, 0) + (1 if t == 0 else t)
            sizes = sorted(leaves)
            counts0 = tuple(leaves[s] for s in sizes)
            pats = []

            def rec(i, cur, tot):
                if i == len(sizes):
                    pats.append((tuple(cur), tot))
                    return
                for c in range(0, min(counts0[i], int((cap - tot) / sizes[i])) + 1):
                    cur.append(c)
                    rec(i + 1, cur, tot + c * sizes[i])
                    cur.pop()
            rec(0, [], F(0))

            @lru_cache(None)
            def dp(j, counts, last):
                if j == n:
                    return {(F(0), ())}
                out = set()
                for idx in range(last, len(pats)):
                    c, tot = pats[idx]
                    if all(a >= b for a, b in zip(counts, c)):
                        rem = tuple(a - b for a, b in zip(counts, c))
                        for t2, d2 in dp(j + 1, rem, idx):
                            out.add((tot + t2, tuple(sorted(d2 + (cap - tot,)))))
                return out
            for tot, defs in dp(0, counts0, 0):
                u = 1 - tot
                if u < below:
                    res.setdefault(u, set()).add((k1, types, defs))
    return res


def one_use_fraction(v, ks=KS):
    """一个“还差 v”的节点（v 已归一化，和为 1）再用一次 app，最多能直接分掉多少比例。"""
    return max(F(sum(int(k * x) for x in v), k) for k in ks)


def lower_bound(n=7):
    """严格下界：E = 2 + P(T>2) + P(T>3) + ...，P(T>t) ≥ 5^(−t)。

    两次以后没分完的 u：u ≥ 1/15 时直接用 5^(−t) 估后面的项；u 更小时，没分完的那一格再用一次最多分掉
    one_use_fraction，于是 P(T>3) ≥ u (1 − 那个比例)。返回 (下界, 每种 u 的情况)。
    """
    res = two_use_unresolved(n)
    tail3 = F(1, 100)          # Σ_{t≥3} 5^{-t}
    tail4 = F(1, 500)          # Σ_{t≥4} 5^{-t}
    cases = []
    for u, items in sorted(res.items()):
        worst = None
        for k1, types, defs in items:
            v = [d / u for d in defs if d > 0]
            b = 2 + u + u * (1 - one_use_fraction(v)) + tail4
            worst = b if worst is None else min(worst, b)
        cases.append((u, worst))
    beyond = 2 + F(1, 15) + tail3
    return min([b for _, b in cases if _ < F(1, 15)] + [beyond]), cases


# ---------- 第 4 问：每次的人数必须是不超过 67 的质数，70 人、最多两次 ----------
def prime_split(N=70, pmax=67):
    """第一次 p1 人、第二次在每个分支里用质数 q 人。每人的概率 = (1/p1) Σ (他在 q 分支里的格数)/q。

    论证（见页面）：q 只能是 N 的质因数；对每人 Σ A_q · (N/q) = p1。枚举所有解。
    """
    primes = [p for p in range(2, pmax + 1) if all(p % q for q in range(2, p))]
    qs = [p for p in primes if N % p == 0]
    sols = []
    def rec(i, rest, cur):
        if i == len(qs):
            if rest == 0:
                sols.append(tuple(cur))
            return
        w = N // qs[i]
        for a in range(rest // w + 1):
            rec(i + 1, rest - a * w, cur + [a])
    for p1 in primes:
        before = len(sols)
        rec(0, p1, [])
        for s in sols[before:]:
            pass
        sols[before:] = [(p1, dict(zip(qs, s))) for s in sols[before:]]
    return sols


def seventy():
    """第一次 59 人（当 59 个标签用）；前 35 个分支 2 人、接着 14 个分支 5 人、最后 10 个分支 7 人。"""
    two = [use(L(2 * i), L(2 * i + 1)) for i in range(35)]
    five = [use(*[L(5 * i + t) for t in range(5)]) for i in range(14)]
    sev = [use(*[L(7 * i + t) for t in range(7)]) for i in range(10)]
    return use(*(two + five + sev))


def simulate(tree, n, trials=100000, seed=0):
    """按树真的掷 app，返回 (每人被选中的频率, 平均用几次)。"""
    rng = random.Random(seed)
    cnt = [0] * n
    uses = 0
    for _ in range(trials):
        t = tree
        while True:
            if t[0] == "leaf":
                cnt[t[1]] += 1
                break
            if t[0] == "restart":
                t = tree
                continue
            uses += 1
            t = t[1][rng.randrange(len(t[1]))]
    return [c / trials for c in cnt], uses / trials


def grid_values(n=7, ks=KS, iters=500):
    """网格策略：每个“剩余结果数” r 的期望还要几次、最优的人数 k，以及每个 k 的值（浮点）。"""
    f = [0.0] * n
    def val(r, k, f):
        m = r * k
        return 1 + (m % n / m) * f[m % n] if m >= n else 1 + f[m]
    for _ in range(iters):
        f = [0.0] + [min(val(r, k, f) for k in ks) for r in range(1, n)]
    return {r: (f[r], {k: val(r, k, f) for k in ks}) for r in range(1, n)}
