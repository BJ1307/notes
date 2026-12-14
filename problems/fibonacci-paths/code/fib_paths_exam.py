from collections import defaultdict, deque


def count_fib_paths(n, value, edges):
    edges = sorted(set(map(tuple, edges)))              # 同一对点只算一条边
    out = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        out[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:                                            # Kahn 拓扑排序
        u = q.popleft()
        order.append(u)
        for v in out[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) < n:
        return -1                                       # 有环：路径无穷多
    F = [0] * n                                         # 进入 v 的所有路径数
    S = [0] * n                                         # 其中没有三元组的
    G = [defaultdict(int) for _ in range(n)]            # 按上一个点的值分组
    ans = len(edges)                                    # 单边路径
    for v in order:
        for w in out[v]:
            f = 1 + F[v]
            g = 1 + S[v] - G[v].get(value[w] - value[v], 0)
            ans += f - g
            F[w] += f
            S[w] += g
            G[w][value[v]] += g
    return ans


if __name__ == "__main__":
    import sys
    data = sys.stdin.read().split()
    n, m = int(data[0]), int(data[1])
    value = list(map(int, data[2:2 + n]))
    e = data[2 + n:2 + n + 2 * m]
    print(count_fib_paths(n, value, [(int(e[2 * i]), int(e[2 * i + 1])) for i in range(m)]))
