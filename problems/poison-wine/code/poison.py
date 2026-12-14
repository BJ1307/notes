"""一瓶毒酒、10 只老鼠、一小时：二进制编号。只用来核对页面里的手算。"""
from itertools import product


def plan(bottles=1000, rats=10):
    """第 b 瓶（从 0 开始）给第 r 只老鼠喝，当且仅当 b 的二进制第 r 位是 1。"""
    assert bottles <= 2 ** rats
    return {b: [r for r in range(rats) if (b >> r) & 1] for b in range(bottles)}


def decode(dead, rats=10):
    return sum(1 << r for r in dead)


def check_all(bottles=1000, rats=10):
    p = plan(bottles, rats)
    return all(decode(p[b], rats) == b for b in range(bottles))


def max_bottles(rats=10, hours=1):
    """每只老鼠有 hours + 1 种结局（第几小时死，或活着）。"""
    return (hours + 1) ** rats


def pairs_distinguishable(vecs):
    """恰好两瓶有毒：死掉的老鼠是两瓶编码的“或”。所有两两的“或”互不相同才分得出。"""
    seen = set()
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            o = vecs[i] | vecs[j]
            if o in seen:
                return False
            seen.add(o)
    return True


def greedy_two_poison(rats=10, seeds=30):
    """随机顺序贪心：能加就加。返回找到的最大方案（一组编码）。"""
    import random
    best = []
    for seed in range(seeds):
        rng = random.Random(seed)
        vecs = list(range(1 << rats))
        rng.shuffle(vecs)
        chosen, ors = [], set()
        for v in vecs:
            new = [c | v for c in chosen]
            if len(set(new)) < len(new) or any(o in ors for o in new):
                continue
            ors.update(new)
            chosen.append(v)
        if len(chosen) > len(best):
            best = chosen
    return best


def exact_two_poison_max(rats):
    """小规模穷举（rats ≤ 5）：恰好两瓶有毒时最多能分多少瓶。"""
    n = 1 << rats
    best = [0]

    def go(start, chosen, ors):
        best[0] = max(best[0], len(chosen))
        if len(chosen) + (n - start) <= best[0]:
            return
        for v in range(start, n):
            new = [c | v for c in chosen]
            if len(set(new)) < len(new) or any(o in ors for o in new):
                continue
            go(v + 1, chosen + [v], ors | set(new))

    go(0, [], frozenset())
    return best[0]


def min_worst_deaths(bottles=1000, rats=10):
    """让最坏情况下死的老鼠最少：用 1 最少的编码。返回最多死几只。"""
    from math import comb
    total, w = 0, 0
    while True:
        total += comb(rats, w)
        if total >= bottles:
            return w
        w += 1
