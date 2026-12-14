"""三个抽屉里的三双袜子（第 209 题）。三种颜色各 2 只，放进 3 个抽屉、每个抽屉 2 只（同一抽屉不一定同色）。
纸笔结论：①盲抽最坏要 4 只才保证有一双同色（3 种颜色，抽屉原理）；②随机抽 x 只，同色对数的期望 = 3 × C(4, x−2)/C(6, x)
= x(x − 1)/10；③记得每只来自哪个抽屉、抽出来能看到颜色：把两个抽屉的 4 只都抽出来，第三个抽屉就是剩下的两只，4 只够，3 只不够。
代码只用来核对。"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations
from math import comb

SOCKS = ("A", "A", "B", "B", "C", "C")


def layouts():
    """所有布局：每个抽屉一个排好序的二元组（抽屉有编号，抽屉内部不分先后）。"""
    out = set()
    for p in permutations(SOCKS):
        out.add(tuple(tuple(sorted(p[2 * i:2 * i + 2])) for i in range(3)))
    return sorted(out)


def expected_pairs(x):
    """随机不放回抽 x 只，凑成同色对的期望个数（精确枚举）。"""
    tot = F(0)
    combs = list(combinations(range(6), x))
    for c in combs:
        colors = [SOCKS[i] for i in c]
        tot += sum(1 for col in "ABC" if colors.count(col) == 2)
    return tot / len(combs)


def formula_pairs(x):
    return F(3 * comb(4, x - 2), comb(6, x)) if x >= 2 else F(0)


def blind_guarantee():
    """盲抽：你决定从每个抽屉抽几只（不看颜色），对手决定布局和你拿到抽屉里的哪一只。
    返回保证有同色对的最少只数。"""
    L = layouts()
    for k in range(1, 7):
        ok_some_plan = False
        for plan in ((i, j, k - i - j) for i in range(3) for j in range(3) if 0 <= k - i - j <= 2):
            ok = True
            for lay in L:
                choices = []
                for d, n in enumerate(plan):
                    choices.append(list(combinations(lay[d], n)))
                # 对手挑一种拿法，让你没有同色对
                from itertools import product
                for pick in product(*choices):
                    got = [c for part in pick for c in part]
                    if all(got.count(col) < 2 for col in "ABC"):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                ok_some_plan = True
                break
        if ok_some_plan:
            return k
    return None


def identify_minimax():
    """记得袜子来自哪个抽屉、抽出来看得到颜色；每次自己选从哪个抽屉抽，对手决定抽到抽屉里的哪一只。
    返回保证能推出全部布局的最少只数（最坏情况）。"""
    L = layouts()

    def consistent(seen):
        out = []
        for lay in L:
            good = True
            for d in range(3):
                rest = list(lay[d])
                for c in seen[d]:
                    if c in rest:
                        rest.remove(c)
                    else:
                        good = False
                        break
                if not good:
                    break
            if good:
                out.append(lay)
        return out

    @lru_cache(maxsize=None)
    def need(seen):
        cons = consistent(seen)
        if len(cons) <= 1:
            return 0
        best = 99
        for d in range(3):
            if len(seen[d]) == 2:
                continue
            colors = set()
            for lay in cons:
                rest = list(lay[d])
                for c in seen[d]:
                    rest.remove(c)
                colors.update(rest)
            worst = 0
            for c in colors:                      # 对手挑最坏的颜色（必须和某个布局一致）
                s = list(seen); s[d] = tuple(sorted(seen[d] + (c,))); s = tuple(s)
                if consistent(s):
                    worst = max(worst, 1 + need(s))
            best = min(best, worst)
        return best

    return need(((), (), ()))


# ---------- 核对和拓展 ----------

def one_each_then():
    """第 3 问的对照：先从每个抽屉各抽一只（被迫），之后再按最优策略抽，最坏一共要几只。"""
    L = layouts()
    worst = 0
    for lay in L:
        for a in set(lay[0]):
            for b in set(lay[1]):
                for c in set(lay[2]):
                    seen = ((a,), (b,), (c,))
                    worst = max(worst, 3 + _need_n(3, seen))
    return worst


@lru_cache(maxsize=None)
def layouts_n(n):
    """拓展 1：n 种颜色各 2 只，放进 n 个抽屉、每个 2 只的所有布局。"""
    socks = [chr(65 + i) for i in range(n) for _ in range(2)]
    out = set()
    for p in set(permutations(socks)):
        out.add(tuple(tuple(sorted(p[2 * i:2 * i + 2])) for i in range(n)))
    return sorted(out)


def _fits(lay, d, seen_d):
    """抽屉 d 的内容 lay[d] 是否包含已经看到的 seen_d。"""
    rest = list(lay[d])
    for c in seen_d:
        if c in rest:
            rest.remove(c)
        else:
            return False
    return True


_MEMO = {}


def _need_n(n, seen, cons=None):
    """已经看到 seen（每个抽屉看到的颜色）、和它一致的布局是 cons 时，最坏还要抽几只。"""
    key = (n, seen)
    if key in _MEMO:
        return _MEMO[key]
    if cons is None:
        cons = [lay for lay in layouts_n(n) if all(_fits(lay, d, seen[d]) for d in range(n))]
    if len(cons) <= 1:
        _MEMO[key] = 0
        return 0
    best = 99
    for d in range(n):
        if len(seen[d]) == 2:
            continue
        worst = 0
        for c in {c for lay in cons for c in lay[d]}:
            s = list(seen); s[d] = tuple(sorted(seen[d] + (c,))); s = tuple(s)
            sub = [lay for lay in cons if _fits(lay, d, s[d])]
            if sub:
                worst = max(worst, 1 + _need_n(n, s, sub))
            if worst >= best:
                break
        best = min(best, worst)
    _MEMO[key] = best
    return best


def identify_n(n):
    """拓展 1：n 种颜色、n 个抽屉时，保证推出布局的最少只数。"""
    return _need_n(n, tuple(() for _ in range(n)))


def first_pair_mean(n=3):
    """拓展 2：随机顺序一只只抽，第一次凑成一双时平均抽了几只：Σ_k P(前 k 只颜色全不同)。"""
    return sum(F(comb(n, k) * 2 ** k, comb(2 * n, k)) for k in range(n + 1))


def pair_count_dist(x, n=3):
    """拓展 2：随机抽 x 只时同色对个数的分布（精确枚举）。"""
    socks = [i for i in range(n) for _ in range(2)]
    from collections import Counter
    cnt = Counter()
    cs = list(combinations(range(2 * n), x))
    for c in cs:
        col = [socks[i] for i in c]
        cnt[sum(1 for k in range(n) if col.count(k) == 2)] += 1
    return {k: F(v, len(cs)) for k, v in sorted(cnt.items())}
