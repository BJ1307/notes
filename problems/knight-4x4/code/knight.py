"""4×4 棋盘上马能不能不重复地走遍所有格子（第 183 题）。
纸笔证明：四个角各只有 2 个落点，而且对角的两个角共用这两个落点；所以两个端点只能是“每对对角里各一个角”。
这时 4 个角一共要用 6 条和中间 4 格相连的边，中间 4 格只剩 2 条边连到边上的 8 格；路线只能进出边上的 8 格一次，
可是边上 8 格之间的马步正好是两个互不相连的 4 圈，一次走不完。所以不行。代码只用来核对。"""
from itertools import product

MOVES = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]


def neighbors(r, c, R=4, C=4):
    return [(r + a, c + b) for a, b in MOVES if 0 <= r + a < R and 0 <= c + b < C]


def graph(R=4, C=4):
    return {(r, c): neighbors(r, c, R, C) for r, c in product(range(R), range(C))}


def count_paths(R=4, C=4, closed=False, limit=None):
    """数所有有向的哈密顿路径（马的周游），closed=True 时只数能回到起点的。"""
    G = graph(R, C)
    N = R * C
    count = 0

    def dfs(v, seen, depth, start):
        nonlocal count
        if limit and count >= limit:
            return
        if depth == N:
            if not closed or start in G[v]:
                count += 1
            return
        for w in G[v]:
            if w not in seen:
                seen.add(w)
                dfs(w, seen, depth + 1, start)
                seen.discard(w)

    for s in G:
        dfs(s, {s}, 1, s)
    return count


def warnsdorff(R=5, C=5, start=(0, 0)):
    """找一条周游：每次走到“下一步落点最少”的格子（Warnsdorff 规则），找不到时退回普通搜索。"""
    G = graph(R, C)
    N = R * C

    def dfs(path, seen):
        if len(path) == N:
            return path
        v = path[-1]
        nxt = sorted((w for w in G[v] if w not in seen), key=lambda w: sum(u not in seen for u in G[w]))
        for w in nxt:
            seen.add(w)
            res = dfs(path + [w], seen)
            if res:
                return res
            seen.discard(w)
        return None

    return dfs([start], {start})


def corner_structure():
    """角的落点：(0,0) 和 (3,3) 都只能到 {(1,2),(2,1)}；(0,3) 和 (3,0) 都只能到 {(1,1),(2,2)}。"""
    G = graph()
    return {c: sorted(G[c]) for c in [(0, 0), (3, 3), (0, 3), (3, 0)]}


def edge_cycles():
    """边上（非角）8 格之间的马步：返回连通分量。"""
    E = [(0, 1), (0, 2), (1, 0), (2, 0), (1, 3), (2, 3), (3, 1), (3, 2)]
    G = graph()
    adj = {v: [w for w in G[v] if w in E] for v in E}
    comps, seen = [], set()
    for v in E:
        if v in seen:
            continue
        stack, comp = [v], []
        seen.add(v)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        comps.append(sorted(comp))
    return comps, adj


# ---------- 拓展 ----------

def longest_path(R=4, C=4):
    """拓展 2：不重复地最多能走几格，并给出一条这样的路线。"""
    G = graph(R, C)
    best = []

    def dfs(path, seen):
        nonlocal best
        if len(path) > len(best):
            best = list(path)
        for w in G[path[-1]]:
            if w not in seen:
                seen.add(w)
                path.append(w)
                dfs(path, seen)
                path.pop()
                seen.discard(w)

    for s in G:
        dfs([s], {s})
    return best


def outer_inner_check(n):
    """拓展 1：4×n 棋盘，第 0、3 行（外）只能跳到第 1、2 行（内）。返回是否成立。"""
    G = graph(4, n)
    return all(w[0] in (1, 2) for (r, c), nb in G.items() if r in (0, 3) for w in nb)
