"""第 112 题第二页：另一份面经里的规则变体和追问。

- 小牌堆上的精确动态规划（Python 参考实现，测试里和 C++ 逐个对照）
- 几个只需要纸笔的账：谁来玩的报价中心、一串不同局的 market、花钱知道对方方向、保险
"""
import json
import subprocess
from functools import lru_cache
from math import erf, exp, pi, sqrt
from pathlib import Path

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
DIAG, ANTI = (0, 4, 8), (6, 4, 2)          # 主对角线左上到右下；反对角线左下到右上


def make_rules(mode):
    f = set(mode.split(","))
    return dict(count="count" in f, diaginc="diaginc" in f, antiinc="antiinc" in f, norepeat="norepeat" in f,
                touch="touch" in f, nodiag="nodiag" in f, two="two" in f and "twoonce" not in f, twoonce="twoonce" in f,
                guard=(0, 4, 8) if "guardmain" in f else (2, 4, 6) if "guardanti" in f else None)


def score(g, R):
    if R["count"]:
        return sum(1 for x in g if x)
    return sum(sum(g[i] for i in L) for L in LINES[:6 if R["nodiag"] else 8] if all(g[i] for i in L))


def inc_ok(g, cells, pos, v, touch):
    for j, c in enumerate(cells):
        w = g[c]
        if j == pos or not w or (touch and abs(j - pos) != 1):
            continue
        if (j < pos and w >= v) or (j > pos and w <= v):
            return False
    return True


def legal(g, cell, v, R):
    if g[cell]:
        return False
    if R.get("guard") and sum(1 for x in g if x) < 3 and cell not in R["guard"]:   # 前三张只能放在指定的对角线上
        return False
    r, c = divmod(cell, 3)
    if not inc_ok(g, (r * 3, r * 3 + 1, r * 3 + 2), c, v, R["touch"]) or not inc_ok(g, (c, c + 3, c + 6), r, v, R["touch"]):
        return False
    for line, flag in ((DIAG, R["diaginc"]), (ANTI, R["antiinc"])):
        if cell in line:
            if flag and not inc_ok(g, line, line.index(cell), v, R["touch"]):
                return False
            if R["norepeat"] and any(g[i] == v for i in line):
                return False
    return True


def solve(mode, nv=10, copies=4):
    """最优玩法的期望。小牌堆上用（nv × copies 张牌）。"""
    R = make_rules(mode)

    def counts(g):
        cnt = {v: copies for v in range(1, nv + 1)}
        for x in g:
            if x:
                cnt[x] -= 1
        return cnt, nv * copies - sum(1 for x in g if x)

    @lru_cache(maxsize=None)
    def V(g, opt):
        if all(g):
            return score(g, R)
        cnt, left = counts(g)

        def best(v):
            vals = [V(g[:i] + (v,) + g[i + 1:], opt) for i in range(9) if legal(g, i, v, R)]
            return max(vals) if vals else None

        def one():
            tot = 0.0
            for v, c in cnt.items():
                if c > 0:
                    b = best(v)
                    tot += c / left * (score(g, R) if b is None else b)
            return tot

        def two():
            tot = 0.0
            for a, ca in cnt.items():
                for b, cb in cnt.items():
                    cb2 = cb - (a == b)
                    if ca <= 0 or cb2 <= 0:
                        continue
                    xs = [x for x in (best_o(a), best_o(b)) if x is not None]
                    tot += ca / left * cb2 / (left - 1) * (max(xs) if xs else score(g, R))
            return tot

        def best_o(v):                                   # 用掉机会以后的价值
            vals = [V(g[:i] + (v,) + g[i + 1:], False) for i in range(9) if legal(g, i, v, R)]
            return max(vals) if vals else None

        if R["two"]:
            return two() if left >= 2 else one()
        if R["twoonce"] and opt:
            return max(one(), two() if left >= 2 else 0.0)
        return one()

    return V((0,) * 9, R["twoonce"])


# ---------------- C++ 引擎 ----------------

def run_cpp(exe, mode, nv=10, copies=4, sims=None):
    args = [str(exe), mode, str(nv), str(copies)] + ([str(sims)] if sims else [])
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    d = {}
    for line in out.strip().splitlines():
        k, *rest = line.split()
        d[k] = rest[0] if len(rest) == 1 else rest
    return d


# ---------------- 纸笔的账 ----------------

def who_plays_centre(e_you, e_him, half):
    """他买就由他来玩（你付他的分数），他卖就由你来玩：中心放在两人期望的中点，你的期望 = 半宽 + (你 − 他)/2。"""
    c = (e_you + e_him) / 2
    return c, half + (e_you - e_him) / 2


def edge_vs_error(half, err_mean_abs):
    """面试官知道真实值、挑对他好的一边：一个 market 的期望 = 半宽 − 平均偏差。"""
    return half - err_mean_abs


def Phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def phi(z):
    return exp(-z * z / 2) / sqrt(2 * pi)


def learn_side_gain(s=1.0, grid=4000):
    """你的中心误差 e ~ N(0, s²)。知道了他上一笔买还是卖（= e 的符号），把中心挪 E[e | 符号] = ±0.80s。
    返回 (挪之前的平均偏差, 挪之后的平均偏差)。"""
    m = s * sqrt(2 / pi)
    # 半正态 X = |e|：E|X − m| 数值积分
    tot = 0.0
    dx = 8 * s / grid
    for i in range(grid):
        x = (i + 0.5) * dx
        tot += abs(x - m) * 2 * phi(x / s) / s * dx
    return m, tot


def insurance(hist, ask, bid, cap):
    """保险：亏损超过 cap 的部分由保险赔。返回 (你是空头时平均赔多少, 你是多头时平均赔多少)。"""
    short = sum(p * max(x - ask - cap, 0) for x, p in hist.items())
    long_ = sum(p * max(bid - x - cap, 0) for x, p in hist.items())
    return short, long_


def load():
    return json.loads((Path(__file__).resolve().parent / "data" / "variants.json").read_text())
