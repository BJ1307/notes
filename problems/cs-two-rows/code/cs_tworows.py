"""第 332 题（citsec onsite）：两行三张牌（1–13 不重复）的做市游戏。

    a1 a2 a3
    b1 b2 b3
面试官看得到 a1 和 b1（另一版是 a1 和 b3，由对称性完全一样）。合约：
    和 S = 六张之和；最大 MX = max(A 行和, B 行和)；二元 BIN = 100·1{A 行和 > B 行和}（平局算 0）；
    （另一版）积 PR = 六张之积。
做法：把 13×12×11×10×9×8 = 1,235,520 种有序发牌全部列出来，任何条件期望都是对一部分行求平均。
"""
import itertools
import numpy as np

COLS = ["a1", "a2", "a3", "b1", "b2", "b3"]


def deals():
    """所有有序发牌，形状 (1235520, 6)，列顺序 a1 a2 a3 b1 b2 b3。"""
    return np.array(list(itertools.permutations(range(1, 14), 6)), dtype=np.int16)


def contracts(D):
    sA = D[:, :3].sum(1).astype(float); sB = D[:, 3:].sum(1).astype(float)
    return {"和": sA + sB, "最大": np.maximum(sA, sB), "二元": 100.0 * (sA > sB),
            "积": D.astype(float).prod(1)}


def group_mean(D, cols, X):
    """按 cols 这几列的取值分组，返回每一行所在组的 X 平均（= 知道这几张牌的人对 X 的估值）。"""
    if not cols:
        return np.full(len(X), X.mean())
    idx = [COLS.index(c) for c in cols]
    key = np.zeros(len(D), np.int64)
    for i in idx:
        key = key * 14 + D[:, i]
    u, inv = np.unique(key, return_inverse=True)
    s = np.bincount(inv, weights=X); n = np.bincount(inv)
    return (s / n)[inv]


def edge(D, X, revealed=()):
    """在已公开 revealed 的情况下，面试官（多知道 a1、b1）和你的估值之差：标准差和平均绝对值。"""
    mine = group_mean(D, list(revealed), X)
    his = group_mean(D, sorted(set(revealed) | {"a1", "b1"}, key=COLS.index), X)
    d = his - mine
    return d.std(), np.abs(d).mean()


def pnl(D, X, w, revealed=()):
    """你以“自己的估值”为中，报宽度 w。返回（强制成交的期望盈亏，可选成交的期望盈亏，可选时成交的概率）。
    盈亏按面试官的估值计（他的估值是给定他信息时的条件期望，所以这就是你真实的期望盈亏）。"""
    mine = group_mean(D, list(revealed), X)
    his = group_mean(D, sorted(set(revealed) | {"a1", "b1"}, key=COLS.index), X)
    a = np.abs(his - mine)
    return w / 2 - a.mean(), -np.clip(a - w / 2, 0, None).mean(), (a > w / 2).mean()


def his_action(theta, mid, w, forced):
    """面试官的反应：估值高于卖价就买，低于买价就卖；可选时在区间内不成交；强制且恰好在中间时记为不交易（无差别）。"""
    if theta > mid + (w / 2 if not forced else 0):
        return "买"
    if theta < mid - (w / 2 if not forced else 0):
        return "卖"
    return "不交易"


def consistent(D, Xs, revealed, history):
    """所有和“公开的牌 + 面试官过去的反应”一致的发牌。history 里每条是 (合约名, 当时已公开的牌, 中, 宽, 是否强制, 他的反应)。"""
    ok = np.ones(len(D), bool)
    for c, v in revealed.items():
        ok &= D[:, COLS.index(c)] == v
    for name, rev, mid, w, forced, act in history:
        his = group_mean(D, sorted(set(rev) | {"a1", "b1"}, key=COLS.index), Xs[name])
        if act == "买":
            ok &= his > mid + (w / 2 if not forced else 0)
        elif act == "卖":
            ok &= his < mid - (w / 2 if not forced else 0)
        else:
            ok &= np.abs(his - mid) <= (w / 2 if not forced else 0) + 1e-12
    return ok


PLAN = {"和": (4, False), "最大": (4, True), "二元": (8, False)}   # 每个合约用的宽度、是否强制成交（见正文的比较）


def play_example(D, Xs, hand, reveals=(("a2", "b2"),), plan=PLAN):
    """按顺序在三个合约上报价；每一轮之前公开 reveals 里的牌。你的中间价 = 和所有已知信息（公开的牌、他过去的反应）一致的发牌上的平均。
    返回逐笔记录和最终的仓位盈亏。"""
    row = np.all(D == np.array(hand, dtype=np.int16), axis=1)    # 真实的那一手
    revealed, history, log, pos = {}, [], [], {k: [] for k in plan}
    rounds = [()] + list(reveals)
    for rnd, newcards in enumerate(rounds):
        for c in newcards:
            revealed[c] = hand[COLS.index(c)]
        for name, (w, forced) in plan.items():
            ok = consistent(D, Xs, revealed, history)
            mid = round(Xs[name][ok].mean(), 1)
            his = group_mean(D, sorted(set(revealed) | {"a1", "b1"}, key=COLS.index), Xs[name])[row][0]
            act = his_action(his, mid, w, forced)
            history.append((name, tuple(revealed), mid, w, forced, act))
            ok2 = consistent(D, Xs, revealed, history)
            a1b1 = np.unique(D[ok2][:, [0, 3]], axis=0)
            log.append(dict(轮=rnd + 1, 公开=dict(revealed), 合约=name, 中=mid, 宽=w, 强制=forced, 他的估值=round(his, 2),
                            反应=act, 剩余a1b1组合=len(a1b1), a1加b1范围=(int(a1b1.sum(1).min()), int(a1b1.sum(1).max())),
                            a1减b1范围=(int((a1b1[:, 0] - a1b1[:, 1]).min()), int((a1b1[:, 0] - a1b1[:, 1]).max()))))
            if act == "买":
                pos[name].append(("卖给他", mid + w / 2))
            elif act == "卖":
                pos[name].append(("从他买", mid - w / 2))
    final = {k: Xs[k][row][0] for k in plan}
    pnl = {k: sum((p - final[k]) if side == "卖给他" else (final[k] - p) for side, p in v) for k, v in pos.items()}
    return log, pos, final, pnl


def book_after(D, Xs, hand, log, pos):
    """例子结束时（最后一轮之后），用和全部公开信息、他全部反应一致的发牌，算每个合约的公允价值、
    你的仓位的期望盈亏和标准差。"""
    revealed = dict(log[-1]["公开"])
    history = [(r["合约"], tuple(r["公开"]), r["中"], r["宽"], r["强制"], r["反应"]) for r in log]
    ok = consistent(D, Xs, revealed, history)
    out = {}
    total = np.zeros(ok.sum())
    for k, trades in pos.items():
        q = sum(+1 if s == "从他买" else -1 for s, _ in trades)
        cost = sum(p if s == "从他买" else -p for s, p in trades)
        pl = q * Xs[k][ok] - cost
        total = total + pl
        out[k] = dict(仓位=q, 公允=Xs[k][ok].mean(), 期望盈亏=pl.mean(), 标准差=pl.std())
    out["合计"] = dict(仓位=None, 公允=None, 期望盈亏=total.mean(), 标准差=total.std())
    return out, int(ok.sum())


def mental_moments():
    """心算用的方差：一张牌、一行三张、两行之和、两行之差。"""
    v1 = (13 ** 2 - 1) / 12
    row = 3 * v1 * (13 - 3) / (13 - 1)
    both = 6 * v1 * (13 - 6) / (13 - 1)
    cov = (both - 2 * row) / 2
    diff = 2 * row - 2 * cov
    return dict(card=v1, row=row, both=both, cov=cov, diff=diff)
