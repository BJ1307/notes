"""第 47 题：有向图里的 Fibonacci 路径计数。

路径 = 顶点序列 v0 → v1 → … → vk（k ≥ 1 条边，每一步都沿着图里的一条边）。
它是 Fibonacci 路径，当且仅当：恰好一条边；或者存在连续三个顶点 a → b → c 满足 value[a] + value[b] = value[c]。

主方法（图是 DAG，即没有环）：以"边"为状态做动态规划，
  f(e) = 以边 e 结尾的路径总数，g(e) = 以边 e 结尾、而且一个 Fibonacci 三元组都没有的路径数。
  答案 = 边数 + Σ_e (f(e) − g(e))。
"""
from collections import defaultdict, deque


def topo_order(n, edges):
    """Kahn 算法：反复取出入度为 0 的点。返回拓扑序；有环时返回 None。"""
    indeg = [0] * n
    out = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in out[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == n else None


def is_fib_path(path, value):
    """按定义判断一条路径（顶点列表）是不是 Fibonacci 路径。"""
    if len(path) == 2:
        return True
    return any(value[path[i]] + value[path[i + 1]] == value[path[i + 2]] for i in range(len(path) - 2))


def all_paths(n, edges):
    """暴力：从每个点出发 DFS，列出所有路径（只适用于小的 DAG）。"""
    out = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
    res = []

    def dfs(path):
        for w in out[path[-1]]:
            res.append(path + [w])
            dfs(path + [w])

    for s in range(n):
        dfs([s])
    return res


def brute(n, value, edges):
    return sum(is_fib_path(p, value) for p in all_paths(n, edges))


def count_dag(n, value, edges, trace=None):
    """O(V + E) 的动态规划（期望时间，用哈希表）。trace 是列表时，记下每条边的 f、g。

    对每个点 v，汇总所有"进入 v 的边"的信息：
      F[v]  = Σ_{u→v} f(u, v)
      S[v]  = Σ_{u→v} g(u, v)
      G[v][a] = Σ_{u→v, value[u] = a} g(u, v)   （按前一个点的值分组）
    处理从 v 出去的边 v → w：
      f(v, w) = 1 + F[v]                         1 是"只有这一条边"的路径
      g(v, w) = 1 + S[v] − G[v][value[w] − value[v]]   去掉"u → v → w 构成三元组"的那些
    """
    order = topo_order(n, edges)
    if order is None:
        raise ValueError("图里有环：按'路径可以重复走'的理解，路径有无穷多条")
    out = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
    F = [0] * n
    S = [0] * n
    G = [defaultdict(int) for _ in range(n)]
    total = 0
    for v in order:                                  # 拓扑序保证：处理 v 时，所有进入 v 的边都已经算好
        for w in out[v]:
            f = 1 + F[v]
            g = 1 + S[v] - G[v].get(value[w] - value[v], 0)
            total += f - g                           # 以 v→w 结尾、至少含一个三元组的路径
            F[w] += f
            S[w] += g
            G[w][value[v]] += g
            if trace is not None:
                trace.append((v, w, f, g))
    return total + len(edges)                        # 再加上所有单边路径


def count_dag_naive(n, value, edges):
    """不用哈希表的写法：对每条进入 v 的边 (u, v) 和每条出去的边 (v, w) 逐对检查。O(Σ_v 入度·出度)。"""
    order = topo_order(n, edges)
    inc = [[] for _ in range(n)]                     # inc[v] = [(u, f, g), ...]
    out = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
    total = 0
    for v in order:
        for w in out[v]:
            f, g = 1, 1
            for u, fu, gu in inc[v]:
                f += fu
                if value[u] + value[v] != value[w]:
                    g += gu
            total += f - g
            inc[w].append((v, f, g))
    return total + len(edges)


def count_simple_bitmask(n, value, edges):
    """图可能有环时，按"简单路径"（不重复经过顶点）计数。状态 (已访问集合, 前一个点, 当前点, 是否已出现三元组)。

    时间 O(2^n · n · E)，只适用于 n ≲ 15。一般图上数简单路径是 #P 完全问题，不指望有多项式算法。
    """
    out = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
    dp = defaultdict(int)                            # key = (mask, prev, cur, flag)
    for u, v in edges:
        if u != v:                                   # 自环不是简单路径
            dp[(1 << u | 1 << v, u, v, 0)] += 1
    total = 0
    # 按 mask 里 1 的个数从小到大处理：路径只会变长
    for size in range(2, n + 1):
        layer = [(k, c) for k, c in dp.items() if bin(k[0]).count("1") == size]
        for (mask, p, v, flag), c in layer:
            if size == 2 or flag:
                total += c                           # 单边路径，或已含三元组
            for w in out[v]:
                if mask >> w & 1:
                    continue
                nf = flag or (value[p] + value[v] == value[w])
                dp[(mask | 1 << w, v, w, int(nf))] += c
    return total


def brute_simple(n, value, edges):
    """暴力 DFS 列出所有简单路径（不重复顶点），用来核对 bitmask 方法。"""
    out = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
    cnt = 0

    def dfs(path, seen):
        nonlocal cnt
        for w in out[path[-1]]:
            if w in seen:
                continue
            p = path + [w]
            cnt += is_fib_path(p, value)
            dfs(p, seen | {w})

    for s in range(n):
        dfs([s], {s})
    return cnt


def layered(L, width, value_fn=lambda layer, i: layer + i):
    """L 层、每层 width 个点、相邻两层全连接的 DAG：路径数随 L 指数增长。返回 (n, value, edges)。"""
    n = L * width
    value = [value_fn(l, i) for l in range(L) for i in range(width)]
    edges = [(l * width + i, (l + 1) * width + j) for l in range(L - 1) for i in range(width) for j in range(width)]
    return n, value, edges


EXAMPLE = dict(n=6, value=[1, 2, 3, 5, 8, 4],
               edges=[(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 5), (3, 4), (5, 4)])

if __name__ == "__main__":
    ex = EXAMPLE
    print(count_dag(ex["n"], ex["value"], ex["edges"]), brute(ex["n"], ex["value"], ex["edges"]))
