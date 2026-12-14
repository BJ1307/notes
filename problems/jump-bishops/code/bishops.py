"""第 360 题：n×n 棋盘上互不攻击的象最多放几个，以及构造。"""


def construction(n):
    """第一行放满，最后一行放除两个角以外的格子（行、列从 1 开始）。"""
    if n == 1:
        return [(1, 1)]
    return [(1, j) for j in range(1, n + 1)] + [(n, j) for j in range(2, n)]


def non_attacking(cells):
    s = [i + j for i, j in cells]
    d = [i - j for i, j in cells]
    return len(set(s)) == len(cells) and len(set(d)) == len(cells)


def brute_force(n):
    """按“/”方向的对角线（i + j 相同）逐条决定放不放、放在哪，记录用过的“\\”方向对角线。
    返回 (最大个数, 达到最大的摆法数)。"""
    diags = {}
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            diags.setdefault(i + j, []).append(i - j)
    keys = sorted(diags)
    best = [0, 0]

    def dfs(t, used, cnt):
        if cnt + (len(keys) - t) < best[0]:
            return
        if t == len(keys):
            if cnt > best[0]:
                best[0], best[1] = cnt, 1
            elif cnt == best[0]:
                best[1] += 1
            return
        dfs(t + 1, used, cnt)
        for d in diags[keys[t]]:
            if d not in used:
                used.add(d)
                dfs(t + 1, used, cnt + 1)
                used.discard(d)

    dfs(0, set(), 0)
    return tuple(best)
