"""三人选数分代币（第 150 题）。代币 0 到 100（共 101 个），三人依次选一个整数（默认不能重复）。
每个代币归离它最近的人；一样近时归选的数更大的那个人（和题目例子一致：30 归 40、50 归 60）。
倒推：第 3 人对每对 (a, b) 选最好的 c；第 2 人预料到这一点选 b；第 1 人选 a。
第 3 人（以及第 2 人）有好几个一样好的选择时怎么挑，会影响前面的人：默认均匀随机挑一个。"""
from fractions import Fraction as F

L = 101


def shares(xs, tie="larger"):
    """xs：三个人选的数（互不相同）。返回每个人分到的代币数（和 xs 同顺序）。
    相邻两个数 x < y 之间的分界 = ⌈(x + y)/2⌉：小于它的归 x，大于等于它的归 y（一样近归大的）。"""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [F(0)] * len(xs)
    lo = 0
    for k, i in enumerate(order):
        if k + 1 < len(order):
            x, y = xs[i], xs[order[k + 1]]
            if tie == "larger":
                hi = -(-(x + y) // 2)                      # ⌈(x+y)/2⌉
                out[i] += hi - lo
                lo = hi
            else:                                          # tie == "split"：一样近的代币对半分
                if (x + y) % 2 == 0:
                    m = (x + y) // 2
                    out[i] += m - lo + F(1, 2)
                    lo = m + 1
                    out[order[k + 1]] += F(1, 2)
                else:
                    hi = (x + y + 1) // 2
                    out[i] += hi - lo
                    lo = hi
        else:
            out[i] += L - lo
    return out


def solve(p3="random", tie="larger"):
    """倒推。p3：第 3 人在一样好的选择里怎么挑（random 均匀随机 / worst 对第 1 人最差 / best 对第 1 人最好）。
    返回 {a: (第 1 人期望, 第 2 人期望, 第 2 人的最优选择, 每个最优 b 下第 3 人的最优选择)}。"""
    res = {}
    for a in range(L):
        bv = {}
        for b in range(L):
            if b == a:
                continue
            best3, opts = None, []
            for c in range(L):
                if c in (a, b):
                    continue
                s = shares([a, b, c], tie)
                if best3 is None or s[2] > best3:
                    best3, opts = s[2], [s]
                elif s[2] == best3:
                    opts.append(s)
            if p3 == "random":
                u1 = sum(s[0] for s in opts) / len(opts)
                u2 = sum(s[1] for s in opts) / len(opts)
            else:
                pick = (min if p3 == "worst" else max)(opts, key=lambda s: s[0])
                u1, u2 = pick[0], pick[1]
            bv[b] = (u1, u2, best3)
        best2 = max(v[1] for v in bv.values())
        bs = [b for b in bv if bv[b][1] == best2]
        u1 = sum(bv[b][0] for b in bs) / len(bs)
        res[a] = (u1, best2, bs, sum(bv[b][2] for b in bs) / len(bs))
    return res


def best_first(res):
    m = max(v[0] for v in res.values())
    return [a for a in res if res[a][0] == m], m


def third_options(a, b, tie="larger"):
    """给定前两人，第 3 人的每个选择能拿多少（画图用）。"""
    return {c: shares([a, b, c], tie)[2] for c in range(L) if c not in (a, b)}


# ---------- 拓展 ----------

def solve_size(n_tokens, p3="random"):
    """拓展 1：代币改成 0 到 n_tokens − 1（共 n_tokens 个），重新倒推。返回 (最好的 a, 第一个人拿到)。"""
    global L
    old, L = L, n_tokens
    try:
        a, v = best_first(solve(p3))
    finally:
        L = old
    return a, v


def simultaneous_payoff(x, grid=4000):
    """拓展 2（连续版本）：另外两人各自在 [1/4, 3/4] 上均匀随机、互相独立，你站在 x，你的期望地盘。
    用中点网格对两人的位置求平均（确定的数值积分）。"""
    import numpy as np
    t = 0.25 + (np.arange(grid) + 0.5) / grid * 0.5
    y, z = np.meshgrid(t, t, indexing="ij")
    lo, hi = np.minimum(y, z), np.maximum(y, z)
    pay = np.where(x < lo, (x + lo) / 2,
          np.where(x > hi, 1 - (x + hi) / 2,
                   (np.where(y > x, y, z) - np.where(y < x, y, z)) / 2))
    return float(pay.mean())
