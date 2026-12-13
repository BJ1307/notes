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
