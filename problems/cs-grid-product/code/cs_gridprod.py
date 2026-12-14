"""第 330 题（citsec onsite）：3×3 牌阵取一行或一列的乘积。

位置编号（中间是 4）：
    0 1 2
    3 4 5
    6 7 8
9 张牌是 1–13 里不重复的 9 个数（一套花色里发 9 张）。中间的牌一开始就翻开。
每一轮：你选一条线（行或列），翻开其中一张；面试官交换两张牌，让你选的那条线的乘积最小
——最好的一次交换是：线里最大的牌 ↔ 线外最小的牌（线外的更小时才换）。你看得到哪两个位置被交换。
两轮之后你选最后的一条线，得分是它的乘积。
"""
from math import comb
import numpy as np

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8)]
VALS = np.arange(1, 14)


def e3(vals):
    """从 vals 里不放回取 3 个，乘积的期望：用初等对称多项式 e3 = (p1³ − 3 p1 p2 + 2 p3)/6。"""
    v = np.asarray(vals, float)
    p1, p2, p3 = v.sum(), (v**2).sum(), (v**3).sum()
    return (p1**3 - 3 * p1 * p2 + 2 * p3) / 6 / comb(len(v), 3)


def fv_random_line():
    return e3(VALS)


def fv_through_middle(m):
    """过中间的线：m × 另外两张（从剩下 12 张里取）乘积的期望。"""
    r = VALS[VALS != m].astype(float)
    return m * ((r.sum() ** 2 - (r**2).sum()) / 2) / comb(12, 2)


def fv_avoid_middle(m):
    return e3(VALS[VALS != m])


def fv_no_play(m):
    """不玩（不看任何交换）时，只凭中间的牌选线的价值。"""
    return max(fv_through_middle(m), fv_avoid_middle(m))


def order_stats(trials=200_000, seed=0):
    """3 张里最大的期望（被换出去的大牌）和 6 张里最小的期望（被换进来的小牌）。"""
    rng = np.random.default_rng(seed)
    d = np.argsort(rng.random((trials, 13)), 1)[:, :9] + 1
    return d[:, :3].max(1).mean(), d[:, 3:].min(1).mean()


def swap(g, line):
    """面试官的交换：线里最大的 ↔ 线外最小的（线外的更小才换）。原地修改 g，返回 (线内位置, 线外位置) 或 None。"""
    inside = list(line)
    outside = [i for i in range(9) if i not in line]
    imax = max(inside, key=lambda i: g[i])
    jmin = min(outside, key=lambda j: g[j])
    if g[jmin] < g[imax]:
        g[imax], g[jmin] = g[jmin], g[imax]
        return imax, jmin
    return None


def _move(known, sw):
    """已经翻开的牌跟着交换移动。"""
    if not sw:
        return
    i, j = sw
    vi, vj = known.pop(i, None), known.pop(j, None)
    if vi is not None:
        known[j] = vi
    if vj is not None:
        known[i] = vj


def play(g, log=False):
    """一局的策略：
    第 1 轮选上面一行、翻位置 0；交换后 i1（上面一行里）变成小牌，j1（线外）变成大牌。
    第 2 轮选过 i1 的那一列（如果它不含 j1），否则选另一条不含 j1 的线；翻这条线里第一个既没翻过、也不是已知小牌的位置。
    最后：已知的牌用真值，“换出去的大牌”按 max(10.5, 剩余平均)，“换进来的小牌”按 2，其余按剩余平均，
    选估计乘积最大的线。返回 (选的线, 真实乘积[, 记录])。"""
    g = list(g)
    known = {4: g[4]}
    big, small, rec = set(), set(), []
    L1 = (0, 1, 2)
    known[0] = g[0]
    rec.append(("第 1 轮", L1, 0, g[0]))
    sw = swap(g, L1)
    _move(known, sw)
    rec.append(("交换", sw))
    i1 = j1 = None
    if sw:
        i1, j1 = sw
        big.add(j1); small.add(i1)
    col = None if i1 is None else (i1 % 3, i1 % 3 + 3, i1 % 3 + 6)
    if col and j1 not in col:
        L2 = col
    else:
        L2 = [L for L in LINES if (j1 is None or j1 not in L) and L != L1][-1]
    unk = [p for p in L2 if p not in known and p not in small] or [p for p in L2 if p not in known]
    if unk:
        known[unk[0]] = g[unk[0]]
        rec.append(("第 2 轮", L2, unk[0], g[unk[0]]))
    else:
        rec.append(("第 2 轮", L2, None, None))
    sw = swap(g, L2)
    _move(known, sw)
    rec.append(("交换", sw))
    if sw:
        i, j = sw
        big.discard(i); small.discard(j); big.add(j); small.add(i)
    um = (91 - sum(known.values())) / (13 - len(known))

    def est(p):
        if p in known:
            return known[p]
        if p in big:
            return max(10.5, um)
        if p in small:
            return 2.0
        return um
    best = max(LINES, key=lambda L: np.prod([est(p) for p in L]))
    prod = int(np.prod([g[i] for i in best]))
    return (best, prod, rec, g) if log else (best, prod)


def simulate(trials=40_000, seed=7):
    """返回每局的中间牌、策略得分、不玩时（只凭中间牌选线）的得分、完全知道所有牌时最好的线。"""
    rng = np.random.default_rng(seed)
    M, S, B, O = [], [], [], []
    for _ in range(trials):
        g = list(rng.permutation(13)[:9] + 1)
        m = g[4]
        L = (1, 4, 7) if fv_through_middle(m) >= fv_avoid_middle(m) else (0, 1, 2)
        B.append(np.prod([g[i] for i in L]))
        O.append(max(np.prod([g[i] for i in L]) for L in LINES))
        S.append(play(g)[1])
        M.append(m)
    return np.array(M), np.array(S), np.array(B), np.array(O)


def posterior_lines(obs, nsamp=4_000_000, seed=11, chunk=500_000):
    """一局里看到的东西 obs = [(L1, 翻的位置, 看到的值, 交换), (L2, 翻的位置, 看到的值, 交换)] 加上中间牌，
    用拒绝抽样算每条线最终乘积的后验期望：从“中间牌固定”的发牌里抽样，按面试官的规则重放，只留下和观察一致的。"""
    m = obs["middle"]
    rng = np.random.default_rng(seed)
    acc = []
    others = np.array([v for v in range(1, 14) if v != m])
    for _ in range(nsamp // chunk):
        d = others[np.argsort(rng.random((chunk, 12)), 1)[:, :8]]
        G = np.insert(d, 4, m, axis=1)
        ok = np.ones(chunk, bool)
        for L, pos, val, sw in obs["rounds"]:
            if pos is not None:
                ok &= G[:, pos] == val
            inside, outside = list(L), [i for i in range(9) if i not in L]
            imax = np.array(inside)[np.argmax(G[:, inside], 1)]
            jmin = np.array(outside)[np.argmin(G[:, outside], 1)]
            r = np.arange(chunk)
            do = G[r, jmin] < G[r, imax]
            ok &= (~do) if sw is None else (do & (imax == sw[0]) & (jmin == sw[1]))
            idx = np.where(do)[0]
            a = G[idx, imax[idx]].copy()
            G[idx, imax[idx]] = G[idx, jmin[idx]]
            G[idx, jmin[idx]] = a
        acc.append(G[ok])
    A = np.concatenate(acc)
    return A, {L: A[:, list(L)].prod(1).mean() for L in LINES}


def observe(rec):
    """把 play(..., log=True) 的记录整理成 posterior_lines 需要的观察。"""
    return [(r[1], r[2], r[3], s[1]) for r, s in zip(rec[0::2], rec[1::2])]


def posterior_gain(ngames=300, nsamp=2_000_000, seed=21):
    """抽查：同样的信息下，最后一步用"后验期望最高的线"代替简单估计，平均多得多少。
    返回两种选法的得分数组。"""
    rng = np.random.default_rng(seed)
    heur, post = [], []
    for k in range(ngames):
        g = list(rng.permutation(13)[:9] + 1)
        best, prod, rec, gf = play(g, log=True)
        _, ev = posterior_lines({"middle": g[4], "rounds": observe(rec)}, nsamp=nsamp, seed=1000 + k)
        lb = max(ev, key=ev.get)
        heur.append(prod)
        post.append(int(np.prod([gf[i] for i in lb])))
    return np.array(heur), np.array(post)


def play_simple(g):
    """简化策略：不利用翻开的牌，只用中间牌和"换出去的大牌 10.5、换进来的小牌 2"，其余按 7 估计。"""
    g, est = list(g), [7.0] * 9
    est[4] = g[4]
    line = (0, 1, 2)
    for _ in range(2):
        sw = swap(g, line)
        if sw is None:
            break
        i, j = sw
        est[i], est[j] = 2.0, 10.5
        line = next((c for c in LINES if i in c and j not in c and c != line), (6, 7, 8))
    best = max(LINES, key=lambda c: est[c[0]] * est[c[1]] * est[c[2]])
    return int(np.prod([g[p] for p in best]))


def simulate_simple(trials=40_000, seed=7):
    rng = np.random.default_rng(seed)
    return np.array([play_simple(list(rng.permutation(13)[:9] + 1)) for _ in range(trials)])


def swap_stats(trials=200_000, seed=3):
    """第 1 轮（选上面一行）交换以后，被换出去的大牌、换进来的小牌、以及没被换的线外牌的平均值。"""
    rng = np.random.default_rng(seed)
    big, small, rest = [], [], []
    for _ in range(trials):
        g = list(rng.permutation(13)[:9] + 1)
        sw = swap(g, (0, 1, 2))
        if sw:
            i, j = sw
            big.append(g[j]); small.append(g[i])
            rest += [g[p] for p in range(3, 9) if p != j and p != 4]
    return np.mean(big), np.mean(small), np.mean(rest)
