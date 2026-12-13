"""掷骰子、最多掷 k 次、收最后一次：最优策略和期望。只用来核对页面里的手算。"""
from fractions import Fraction as F


def values(kmax=10, faces=6):
    """V[k] = 还能掷 k 次（必须至少掷一次）时的最优期望。V[1] = 3.5，V[k+1] = E[max(X, V[k])]。"""
    V = [None, F(faces + 1, 2)]
    for _ in range(kmax - 1):
        v = V[-1]
        V.append(sum(max(F(x), v) for x in range(1, faces + 1)) / faces)
    return V


def keep_set(k, faces=6):
    """还剩 k 次（含这一次）时，掷出哪些点数就停：点数 > V[k − 1] 时停（相等时随意）。"""
    V = values(k)
    if k == 1:
        return list(range(1, faces + 1))
    return [x for x in range(1, faces + 1) if x > V[k - 1]]


def value_holding(current, more, faces=6):
    """手里已经有一个点数 current（可以直接收），最多再掷 more 次。"""
    if more == 0:
        return F(current)
    return max(F(current), values(more, faces)[more])


def expected_rolls_until_six():
    """免费无限次：掷到 6 为止，几何分布，平均 6 次。"""
    return F(6)


def simulate(k, games=200000, seed=0):
    import random
    rng = random.Random(seed)
    V = values(k)
    tot = 0
    for _ in range(games):
        left = k
        while True:
            x = rng.randint(1, 6)
            left -= 1
            if left == 0 or x > V[left]:
                tot += x
                break
    return tot / games
