"""猜 1..n 里的秘密数：每猜一次付 1 美元（猜中那次也付），猜错会告诉你“大了 / 小了”。

每一种猜法就是一棵二叉搜索树：根是第一次猜的数，左子树是“小了”以后的猜法，右子树是“大了”以后的猜法。
数 k 在树里的深度（根是 1）就是秘密数是 k 时一共付的钱。期望花费 = Σ P(k) × 深度(k)。
"""
from fractions import Fraction as F
from functools import lru_cache


def optimal(probs):
    """最优二叉搜索树（只算猜中的情况）。probs[k-1] = P(k)。

    返回 (cost, roots)：cost[(i, j)] 是只剩 i..j 时（带着它们的概率权重、不除以条件概率）还要付的期望钱，
    roots[(i, j)] 是所有最优的下一次猜法。递推：
        cost(i, j) = W(i, j) + min_r [cost(i, r-1) + cost(r+1, j)]，W 是 i..j 的总概率（这一次猜一定要付）。
    """
    n = len(probs)
    p = [F(x) for x in probs]
    cost, roots = {}, {}
    for i in range(1, n + 2):
        cost[(i, i - 1)] = F(0)
    for length in range(1, n + 1):
        for i in range(1, n - length + 2):
            j = i + length - 1
            w = sum(p[i - 1:j])
            vals = {r: cost[(i, r - 1)] + cost[(r + 1, j)] for r in range(i, j + 1)}
            best = min(vals.values())
            cost[(i, j)] = w + best
            roots[(i, j)] = [r for r, v in vals.items() if v == best]
    return cost, roots


def uniform_total(n):
    """均匀分布时所有 n 个数的深度之和的最小值 C(n)；期望花费 = C(n)/n。"""
    @lru_cache(None)
    def C(m):
        if m == 0:
            return 0
        return m + min(C(L) + C(m - 1 - L) for L in range(m))
    return C(n)


def level_bound(n):
    """计数下界：第 d 次猜最多能猜中 2^(d-1) 个不同的数，所以深度之和至少是 Σ_{i=1}^{n} (⌊log2 i⌋ + 1)。"""
    return sum(i.bit_length() for i in range(1, n + 1))


def tree(roots, i, j, prefix=""):
    """把一棵最优树（每一步取第一个最优的猜法）写成缩进的文字。"""
    if i > j:
        return []
    r = roots[(i, j)][0]
    lines = [f"{prefix}猜 {r}"]
    if i <= r - 1:
        lines.append(f"{prefix}  小了 → 只剩 {i}..{r - 1}")
        lines += tree(roots, i, r - 1, prefix + "    ")
    if r + 1 <= j:
        lines.append(f"{prefix}  大了 → 只剩 {r + 1}..{j}")
        lines += tree(roots, r + 1, j, prefix + "    ")
    return lines


def depths(roots, i, j, d=1, choose=None):
    """按给定的选根规则（默认取第一个最优根）给出每个数的深度。choose(i, j, options) 可以改选别的最优根。"""
    if i > j:
        return {}
    opts = roots[(i, j)]
    r = choose(i, j, opts) if choose else opts[0]
    out = {r: d}
    out.update(depths(roots, i, r - 1, d + 1, choose))
    out.update(depths(roots, r + 1, j, d + 1, choose))
    return out


def skewed(q=F(2, 5), n=11):
    """P(1) = q，其余 n − 1 个数平分 1 − q。"""
    q = F(q)
    return [q] + [(1 - q) / (n - 1)] * (n - 1)


def first_guess_costs(probs):
    """第一次猜 r（之后都按最优）时的期望花费。"""
    cost, _ = optimal(probs)
    n = len(probs)
    w = sum(F(x) for x in probs)
    return {r: w + cost[(1, r - 1)] + cost[(r + 1, n)] for r in range(1, n + 1)}


def threshold(n=11):
    """P(1) = q、其余均分时，q 多大第一次就该猜 1。

    两种树的期望都是 q 的一次函数，分别在 q = 0 和 q = 1 附近取两棵最优树，求交点（精确分数）。
    先猜 1：q·1 + (1 − q)·(其余 n − 1 个数在“多一层”的均匀树里的平均深度)。
    1 放第二层：q·2 + (1 − q)·(其余的平均深度)。
    """
    def line(tree_q):
        # 用 q = tree_q 时的最优树（固定树的形状），算它在任意 q 下的期望：返回 (a, b) 使期望 = a + b q
        _, roots = optimal(skewed(tree_q, n))
        d = depths(roots, 1, n)
        rest = F(sum(d[k] for k in range(2, n + 1)), n - 1)
        return rest, d[1] - rest
    a1, b1 = line(F(99, 100))   # 1 在根上
    a2, b2 = line(F(2, 5))      # P(1) = 0.4 时的最优树：1 在第二层
    return (a2 - a1) / (b1 - b2)


def simulate(probs, roots, games=100000, seed=0):
    """按最优树玩很多局，平均付了多少钱。"""
    import random
    rng = random.Random(seed)
    n = len(probs)
    cum, s = [], 0.0
    for x in probs:
        s += float(x)
        cum.append(s)
    total = 0
    for _ in range(games):
        u = rng.random()
        secret = next(k for k in range(n) if u <= cum[k]) + 1
        i, j, paid = 1, n, 0
        while True:
            r = roots[(i, j)][0]
            paid += 1
            if r == secret:
                break
            if secret < r:
                j = r - 1
            else:
                i = r + 1
        total += paid
    return total / games


def layout(roots, i, j, choose=None, d=1, parent=None):
    """画树用：返回 (深度表, 边列表)。choose 的含义同 depths。"""
    if i > j:
        return {}, []
    opts = roots[(i, j)]
    r = choose(i, j, opts) if choose else opts[0]
    dep, edges = {r: d}, ([(parent, r)] if parent is not None else [])
    for a, b in ((i, r - 1), (r + 1, j)):
        d2, e2 = layout(roots, a, b, choose, d + 1, r)
        dep.update(d2)
        edges += e2
    return dep, edges


def middle(i, j, opts):
    """在所有最优的猜法里取中间那个（画图好看）。"""
    return opts[len(opts) // 2]


def hot_at(k, q=F(2, 5), n=11):
    """P(k) = q，其余 n − 1 个数平分 1 − q。返回 (最优期望, 所有最优的第一次猜法)。"""
    p = [(1 - F(q)) / (n - 1)] * n
    p[k - 1] = F(q)
    cost, roots = optimal(p)
    return cost[(1, n)], roots[(1, n)]


def no_info_cost(probs):
    """只告诉你"不对"、不告诉大小：最好按概率从大到小一个一个猜。"""
    ps = sorted((F(x) for x in probs), reverse=True)
    return sum(i * x for i, x in enumerate(ps, 1))
