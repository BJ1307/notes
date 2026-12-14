"""13 张暗牌，每次花 1 个筹码看两张牌的差的绝对值，最后选两张拿乘积。

基础版：数值 1..10 和三个 0（J、Q、K）。改进版：1..13 全不相同。
做法（本页分析的流程）：固定一张参照牌，依次和其他牌比；每比一次，就用回溯法找出所有和已知差值一致的数值分配，
一旦“目标的两张牌”在所有一致的分配里都确定了，就停止；12 次比完还不确定，再在两张非参照牌之间补比，挑最能分开剩下可能性的那一对。
"""
from collections import Counter
from itertools import combinations

import numpy as np

BASE = [0, 0, 0] + list(range(1, 11))
DISTINCT = list(range(1, 14))


def consistent(obs, values, n=13):
    """obs = {(i, j): d}。返回所有和观察一致的“已涉及的牌 → 数值”的分配（字典列表）。没涉及的牌不列出。"""
    cards = sorted({c for e in obs for c in e})
    if not cards:
        return [{}]
    nbr = {c: [] for c in cards}
    for (i, j), d in obs.items():
        nbr[i].append((j, d)); nbr[j].append((i, d))
    pool = Counter(values)
    out = []
    order = []                                      # 按 BFS 顺序赋值，邻居先确定，剪枝快
    seen = set()
    for c in cards:
        if c in seen:
            continue
        q = [c]; seen.add(c)
        while q:
            x = q.pop(0); order.append(x)
            for y, _ in nbr[x]:
                if y not in seen:
                    seen.add(y); q.append(y)
    assign = {}

    def rec(k):
        if k == len(order):
            out.append(dict(assign)); return
        c = order[k]
        fixed = [(y, d) for y, d in nbr[c] if y in assign]
        if fixed:
            y, d = fixed[0]
            cand = {assign[y] - d, assign[y] + d}
        else:
            cand = set(pool)
        for v in sorted(cand):
            if pool.get(v, 0) <= 0:
                continue
            if all(abs(v - assign[y]) == d for y, d in fixed):
                pool[v] -= 1; assign[c] = v
                rec(k + 1)
                pool[v] += 1; del assign[c]
    rec(0)
    return out


def certain_pair(hyps, target):
    """在所有一致的分配里，有没有两张牌的数值集合一定等于 target（比如 {9, 10}）。返回这两张牌或 None。"""
    if not hyps:
        return None
    cards = sorted(hyps[0])
    for a, b in combinations(cards, 2):
        if all({h[a], h[b]} == target for h in hyps):
            return (a, b)
    return None


def certain_pair_reflect(hyps, targets):
    """改进版：数值只能确定到“整体翻转 v → 14 − v”为止。有没有两张牌，在所有分配里都落在 targets 里的某一对（比如 {6, 8}）。"""
    cards = sorted(hyps[0]) if hyps else []
    for a, b in combinations(cards, 2):
        if all(frozenset((h[a], h[b])) in targets for h in hyps):
            return (a, b)
    return None


def best_extra(obs, hyps, key=None):
    """补比：在已涉及的牌里挑一对 (i, j)。key(h) 给出“我们关心的那部分答案”（比如 9、10 在哪两张牌上）；
    比完以后按结果分组，组内 key 的取值越集中越好（期望的“猜错概率”最小）；key 为 None 时按分配数的平方和。"""
    cards = sorted(hyps[0])
    best, arg = None, None
    for i, j in combinations(cards, 2):
        if (i, j) in obs or (j, i) in obs:
            continue
        if key is None:
            cnt = Counter(abs(h[i] - h[j]) for h in hyps)
            score = sum(c * c for c in cnt.values())
        else:
            by = {}
            for h in hyps:
                by.setdefault(abs(h[i] - h[j]), Counter())[key(h)] += 1
            score = sum(sum(c.values()) - max(c.values()) for c in by.values())
        if best is None or score < best:
            best, arg = score, (i, j)
    return arg


def play(values, perm, done, ref=0, max_extra=8, key=None):
    """按流程玩一局。perm[c] = 第 c 张牌的数值。done(hyps) 返回选中的两张牌或 None。
    返回 (比较次数, 选中的两张牌)。"""
    obs = {}
    others = [c for c in range(13) if c != ref]
    for k, c in enumerate(others):
        obs[(ref, c)] = abs(perm[ref] - perm[c])
        hyps = consistent(obs, values)
        pick = done(hyps)
        if pick:
            return len(obs), pick
    for _ in range(max_extra):
        hyps = consistent(obs, values)
        i, j = best_extra(obs, hyps, key)
        obs[(i, j)] = abs(perm[i] - perm[j])
        hyps = consistent(obs, values)
        pick = done(hyps)
        if pick:
            return len(obs), pick
    return len(obs), None


def simulate(values, done, games=3000, seed=1, key=None):
    rng = np.random.default_rng(seed)
    res = []
    for g in range(games):
        perm = list(rng.permutation(values))
        n, pick = play(values, perm, done, key=key)
        res.append((n, perm[0], pick, perm))
    return res


def target_key(h, target):
    """把一个分配归到“目标的两张牌是哪两张”：返回两张牌的编号（没全出现就返回 None）。"""
    cs = tuple(sorted(c for c, v in h.items() if v in target))
    return cs if len(cs) == len(target) and {h[c] for c in cs} == set(target) else None


def greedy_play(values, perm, done, target, max_cmp=20):
    """自适应：每一步在所有候选比较里，挑“比完以后，目标牌位置的不确定性”期望最小的。
    候选：已涉及的牌两两之间，或者一张已涉及的牌和一张新牌（新牌都对称，只试一张）。"""
    obs = {}
    obs[(0, 1)] = abs(perm[0] - perm[1])
    nxt_new = 2
    while len(obs) < max_cmp:
        hyps = consistent(obs, values)
        pick = done(hyps)
        if pick:
            return len(obs), pick
        known = sorted(hyps[0])
        pool_all = Counter(values)
        cands = [(i, j) for i, j in combinations(known, 2) if (i, j) not in obs and (j, i) not in obs]
        if nxt_new < 13:
            cands += [(i, nxt_new) for i in known]
        best, arg = None, None
        for i, j in cands:
            groups = Counter()
            for h in hyps:
                if j in h:
                    groups[(abs(h[i] - h[j]), target_key(h, target))] += 1
                else:
                    rest = pool_all - Counter(h.values())
                    for v, c in rest.items():
                        hh = dict(h); hh[j] = v
                        groups[(abs(h[i] - v), target_key(hh, target))] += c
            # 按结果分组后，每组里“目标位置”的不同取值个数越少越好
            by_out = {}
            for (d, key), c in groups.items():
                by_out.setdefault(d, Counter())[key] += c
            tot = sum(groups.values())
            score = sum(sum(cc.values()) / tot * (1 - max(cc.values()) / sum(cc.values())) for cc in by_out.values())
            if best is None or score < best - 1e-12:
                best, arg = score, (i, j)
        if arg[1] == nxt_new:
            nxt_new += 1
        obs[arg] = abs(perm[arg[0]] - perm[arg[1]])
    hyps = consistent(obs, values)
    return len(obs), done(hyps)


def play_switch(values, perm, done, key=None, max_cmp=20):
    """改进的流程：先以第 0 张为参照依次比；一旦确定参照牌的数值在 5 以上、而且已经有一张牌确定是 0，
    就改用那张 0 当参照（和 0 比，差值就是数值本身），继续比还没比过的牌；最后不确定的再按 best_extra 补比。"""
    obs, ref = {}, 0
    todo = [c for c in range(13) if c != ref]
    switched = False
    while todo and len(obs) < max_cmp:
        c = todo.pop(0)
        obs[(ref, c)] = abs(perm[ref] - perm[c])
        hyps = consistent(obs, values)
        pick = done(hyps)
        if pick:
            return len(obs), pick, switched
        if not switched:
            rv = {h[0] for h in hyps}
            zeros = [x for x in hyps[0] if x != 0 and all(h[x] == 0 for h in hyps)]
            if min(rv) >= 5 and not zeros and len(rv) == 1:
                # 参照牌确定在中间、但还没有确定的 0（参照是 5 时，0 和 10 离它一样远）：在可能是 0 的牌之间补比一次
                zkey = lambda h: tuple(sorted(x for x, v in h.items() if v == 0))
                i, j = best_extra(obs, hyps, zkey)
                obs[(i, j)] = abs(perm[i] - perm[j])
                hyps = consistent(obs, values)
                pick = done(hyps)
                if pick:
                    return len(obs), pick, switched
                zeros = [x for x in hyps[0] if x != 0 and all(h[x] == 0 for h in hyps)]
            if min(rv) >= 5 and zeros:
                ref, switched = zeros[0], True
    while len(obs) < max_cmp:
        hyps = consistent(obs, values)
        i, j = best_extra(obs, hyps, key)
        obs[(i, j)] = abs(perm[i] - perm[j])
        hyps = consistent(obs, values)
        pick = done(hyps)
        if pick:
            return len(obs), pick, switched
    return len(obs), None, switched


# ---------- 拓展 ----------

def reflect_pairs():
    """拓展 1：改进版里一对牌在一种翻转下是 (a, b)，另一种下是 (14 − a, 14 − b)。
    返回 {(a, b): (期望乘积, 最低乘积)}。"""
    out = {}
    for a in range(1, 14):
        for b in range(a + 1, 14):
            p, q = a * b, (14 - a) * (14 - b)
            out[(a, b)] = ((p + q) / 2, min(p, q))
    return out


def ref5_groups():
    """拓展 2：基础版参照牌是 5、比完其他 12 张以后，按差值分组：每组里的牌只知道“离 5 这么远”。"""
    vals = [v for v in BASE]
    vals.remove(5)
    groups = {}
    for v in vals:
        groups.setdefault(abs(v - 5), []).append(v)
    return groups


def ref5_best_guess():
    """不补比，从这些组里挑两张（同组或不同组）的期望乘积，返回从大到小排好的列表 [(期望, 说明)]。"""
    from itertools import combinations
    g = ref5_groups()
    out = []
    for d in g:                                        # 同一组里拿两张
        cards = g[d]
        if len(cards) >= 2:
            pairs = list(combinations(range(len(cards)), 2))
            out.append((sum(cards[i] * cards[j] for i, j in pairs) / len(pairs), f"差 {d} 的组里拿两张"))
    for d1, d2 in combinations(sorted(g), 2):          # 两个组各拿一张
        m1, m2 = sum(g[d1]) / len(g[d1]), sum(g[d2]) / len(g[d2])
        out.append((m1 * m2, f"差 {d1}、差 {d2} 各拿一张"))
    return sorted(out, reverse=True)
