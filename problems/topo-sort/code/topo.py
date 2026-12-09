"""依赖排序（拓扑排序）：讲义里用到的所有函数。

约定：deps 是一个字典，deps[v] 是 v 依赖的节点集合（v 必须排在这些节点后面）。
只出现在值里、没当过键的字符串也是节点。
"""
import heapq
import random
from collections import defaultdict, deque
from functools import lru_cache


# ---------------------------------------------------------------- 基本工具
def all_nodes(deps):
    """所有出现过的节点：键和值里的都算。保持第一次出现的顺序，结果可复现。"""
    seen = {}
    for v, ds in deps.items():
        seen.setdefault(v, None)
        for d in sorted(ds):
            seen.setdefault(d, None)
    return list(seen)


def check(deps, order):
    """检查一个输出是否合法：不重不漏，并且每个依赖都排在依赖它的节点前面。
    返回 (是否合法, 说明)。"""
    nodes = set(all_nodes(deps))
    if len(order) != len(set(order)):
        return False, "有重复"
    missing = nodes - set(order)
    extra = set(order) - nodes
    pos = {v: i for i, v in enumerate(order)}
    bad = [(d, v) for v, ds in deps.items() for d in sorted(ds) if d in pos and v in pos and pos[d] > pos[v]]
    if missing or extra or bad:
        parts = []
        if missing:
            parts.append(f"缺少 {sorted(missing)}")
        if bad:
            parts.append("先后颠倒 " + ", ".join(f"{d} 应在 {v} 前" for d, v in bad))
        return False, "；".join(parts)
    return True, "正确"


def heights(deps):
    """height(v)：v 下面最长依赖链的边数。没有依赖的节点是 0。"""
    @lru_cache(None)
    def h(v):
        ds = deps.get(v, ())
        return 1 + max(h(d) for d in ds) if ds else 0
    return {v: h(v) for v in all_nodes(deps)}


def depths_bfs(deps):
    """从"根"（没有被任何节点依赖的节点）往下数的 BFS 最短深度。用来说明它在 DAG 里不可靠。"""
    nodes = all_nodes(deps)
    depended = {d for ds in deps.values() for d in ds}
    roots = [v for v in nodes if v not in depended]
    depth, q = {r: 0 for r in roots}, deque(roots)
    while q:
        v = q.popleft()
        for d in sorted(deps.get(v, ())):
            if d not in depth:
                depth[d] = depth[v] + 1
                q.append(d)
    return depth


# ---------------------------------------------------------------- 当时的做法（复现）
def user_approach(deps, trace=False):
    """按面试时的描述复现：每个节点只记一个 parent；从 root 往下给 level（深度）；
    叶子按 level 从深到浅排好放进队列；弹出一个就输出，再把它的 parent 推到队尾（已输出的跳过）。"""
    nodes = all_nodes(deps)
    parent, children = {}, defaultdict(list)
    for p, ds in deps.items():
        for c in sorted(ds):
            parent[c] = p                      # 只有一个位置：多个 parent 时，后写的覆盖先写的
            children[p].append(c)
    roots = [v for v in nodes if v not in parent]
    level, q = {}, deque((r, 0) for r in roots)
    while q:
        v, d = q.popleft()
        level[v] = d
        for c in children[v]:
            q.append((c, d + 1))
    leaves = sorted((v for v in nodes if not children[v]), key=lambda v: (-level[v], v))
    q, out, seen, steps = deque(leaves), [], set(), []
    while q:
        v = q.popleft()
        if v in seen:
            steps.append((v, "已输出过，跳过", list(q)))
            continue
        seen.add(v)
        out.append(v)
        if v in parent:
            q.append(parent[v])
            steps.append((v, f"输出，把 parent {parent[v]} 推到队尾", list(q)))
        else:
            steps.append((v, "输出（没有 parent）", list(q)))
    return (out, steps, leaves, parent) if trace else out


# ---------------------------------------------------------------- 标准解法
def dependency_order(deps):
    """Kahn 算法，考场版。order 同时是输出和队列。有环时抛 ValueError，并列出卡住的节点。"""
    remaining, dependents = {}, {}                 # remaining[v]：v 还有几个依赖没输出
    for node, ds in deps.items():
        remaining.setdefault(node, 0)
        for d in ds:
            remaining.setdefault(d, 0)
            remaining[node] += 1
            dependents.setdefault(d, []).append(node)
    order = [v for v, r in remaining.items() if r == 0]
    i = 0
    while i < len(order):                           # i 之前已处理，i 之后在排队
        for w in dependents.get(order[i], []):
            remaining[w] -= 1
            if remaining[w] == 0:
                order.append(w)
        i += 1
    if len(order) != len(remaining):
        raise ValueError("cycle: " + str(sorted(v for v, r in remaining.items() if r > 0)))
    return order


def dependency_order_short(deps):
    remaining, dependents = {}, {}
    for v, ds in deps.items():
        remaining.setdefault(v, 0)
        for d in ds:
            remaining.setdefault(d, 0); remaining[v] += 1
            dependents.setdefault(d, []).append(v)
    order = [v for v, r in remaining.items() if r == 0]
    for v in order:                                  # 边遍历边追加：Python 的 list 允许
        for w in dependents.get(v, []):
            remaining[w] -= 1
            if remaining[w] == 0: order.append(w)
    if len(order) < len(remaining): raise ValueError("cycle")
    return order


def kahn_trace(deps, node_order=None):
    """逐步记录 Kahn 算法：每一步弹出谁、哪些计数变了、队列变成什么样。
    node_order 决定初始队列和 dependents 的排列顺序（缺省为 all_nodes 的顺序），便于讲解。"""
    nodes = node_order or all_nodes(deps)
    remaining = {v: len(deps.get(v, ())) for v in nodes}
    dependents = defaultdict(list)
    for v in nodes:
        for d in sorted(deps.get(v, ())):
            dependents[d].append(v)
    q = deque(v for v in nodes if remaining[v] == 0)
    rows, out = [("开始", "", "", list(q), dict(remaining))], []
    while q:
        v = q.popleft()
        out.append(v)
        changes = []
        for w in dependents[v]:
            before = remaining[w]
            remaining[w] -= 1
            changes.append(f"{w}: {before}→{remaining[w]}" + ("，入队" if remaining[w] == 0 else ""))
            if remaining[w] == 0:
                q.append(w)
        rows.append((len(out), v, "；".join(changes), list(q), dict(remaining)))
    return out, rows


def dependency_order_dfs(deps):
    """DFS 后序：先把所有依赖输出，再输出自己。递归深度 = 最长依赖链。"""
    state, order = {}, []                           # 1 = 正在访问（在递归栈上），2 = 已输出
    def visit(v):
        if state.get(v) == 2:
            return
        if state.get(v) == 1:
            raise ValueError("cycle at " + v)
        state[v] = 1
        for d in deps.get(v, ()):
            visit(d)
        state[v] = 2
        order.append(v)
    for v in deps:
        visit(v)
    return order


def dependency_order_dfs_iter(deps):
    """DFS 后序的非递归版：自己管一个栈，栈里放 (节点, 它的依赖迭代器)。没有递归深度限制。"""
    state, order = {}, []
    for root in deps:
        if state.get(root):
            continue
        state[root] = 1
        stack = [(root, iter(deps.get(root, ())))]
        while stack:
            v, it = stack[-1]
            for d in it:                            # 找下一个还没输出的依赖
                s = state.get(d)
                if s == 1:
                    raise ValueError("cycle at " + d)
                if s is None:
                    state[d] = 1
                    stack.append((d, iter(deps.get(d, ()))))
                    break
            else:                                   # 依赖全部处理完：输出自己，出栈
                state[v] = 2
                order.append(v)
                stack.pop()
    return order


# ---------------------------------------------------------------- 追问
def lexicographic_order(deps):
    """字典序最小的合法顺序：队列换成小根堆。O((V+E) log V)。"""
    nodes = all_nodes(deps)
    remaining = {v: len(deps.get(v, ())) for v in nodes}
    dependents = defaultdict(list)
    for v in nodes:
        for d in deps.get(v, ()):
            dependents[d].append(v)
    heap = [v for v in nodes if remaining[v] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        v = heapq.heappop(heap)
        out.append(v)
        for w in dependents[v]:
            remaining[w] -= 1
            if remaining[w] == 0:
                heapq.heappush(heap, w)
    if len(out) != len(nodes):
        raise ValueError("cycle")
    return out


def find_cycle(deps):
    """有环时把一个环本身找出来：DFS，遇到"正在访问"的节点就是回边，沿栈回溯得到环。没有环返回 None。"""
    state, stack = {}, []
    def visit(v):
        state[v] = 1
        stack.append(v)
        for d in sorted(deps.get(v, ())):
            if state.get(d) == 1:
                return stack[stack.index(d):] + [d]
            if state.get(d) is None:
                cyc = visit(d)
                if cyc:
                    return cyc
        state[v] = 2
        stack.pop()
        return None
    for v in all_nodes(deps):
        if state.get(v) is None:
            cyc = visit(v)
            if cyc:
                return cyc
    return None


def stuck_nodes(deps):
    """Kahn 跑完后计数仍大于 0 的节点：在环上，或者依赖了环。"""
    out, rows = kahn_trace(deps)
    remaining = rows[-1][4]
    return sorted(v for v, r in remaining.items() if r > 0)


def parallel_schedule(deps, cost=None):
    """可以并行时：每个任务最早什么时候开始、什么时候结束，以及关键路径。
    同一遍 Kahn 里算：finish(v) = cost(v) + 它所有依赖里最晚的 finish。cost 缺省为 1（于是 finish = height + 1）。"""
    order = dependency_order(deps)
    cost = cost or {}
    start, finish, critical_pred = {}, {}, {}
    for v in order:
        ds = deps.get(v, ())
        if ds:
            p = max(ds, key=lambda d: finish[d])
            start[v], critical_pred[v] = finish[p], p
        else:
            start[v], critical_pred[v] = 0.0, None
        finish[v] = start[v] + cost.get(v, 1.0)
    if not finish:
        return {}, {}, []
    end = max(finish, key=finish.get)
    path = [end]
    while critical_pred[path[-1]] is not None:
        path.append(critical_pred[path[-1]])
    return start, finish, path[::-1]


def list_schedule(deps, cost, workers):
    """只有 workers 个人（核）时怎么排：每当有人空闲，就从已就绪的任务里挑"从它到结束还剩的最长路径"最长的那个
    （关键路径优先的列表调度）。返回 (总用时, [(任务, 第几个 worker, 开始, 结束), ...])。
    workers=1 时总用时 = 所有任务时间之和；workers 足够多时 = 关键路径长度。"""
    order = dependency_order(deps)
    dependents = defaultdict(list)
    for v, ds in deps.items():
        for d in ds:
            dependents[d].append(v)
    tail = {}                                         # tail[v]：从 v 开始到全部结束，最长还要多久
    for v in reversed(order):
        tail[v] = cost[v] + max((tail[w] for w in dependents[v]), default=0.0)
    rem = {v: len(deps.get(v, ())) for v in order}
    ready = [(-tail[v], v) for v in order if rem[v] == 0]
    heapq.heapify(ready)
    running, free, t, sched = [], list(range(workers)), 0.0, []
    while ready or running:
        while ready and free:
            _, v = heapq.heappop(ready)
            w = free.pop(0)
            sched.append((v, w, t, t + cost[v]))
            heapq.heappush(running, (t + cost[v], v, w))
        t, v, w = heapq.heappop(running)
        free.append(w); free.sort()
        for u in dependents[v]:
            rem[u] -= 1
            if rem[u] == 0:
                heapq.heappush(ready, (-tail[u], u))
    return max((f for *_, f in sched), default=0.0), sched


def closure(deps, target):
    """只为了算出 target，需要先算哪些节点（target 的依赖闭包），按合法顺序返回。DFS 只访问需要的部分。"""
    need = {}
    def visit(v):
        if v in need:
            return
        need[v] = True
        for d in deps.get(v, ()):
            visit(d)
    visit(target)
    sub = {v: {d for d in deps.get(v, ()) if d in need} for v in need}
    return dependency_order(sub)


def downstream(deps, changed):
    """某些输入变了：哪些节点需要重算（所有直接或间接依赖它们的节点），按合法顺序返回。
    这是"依赖闭包"的反方向，沿 dependents 走。"""
    dependents = defaultdict(list)
    for v, ds in deps.items():
        for d in ds:
            dependents[d].append(v)
    dirty, q = set(changed), deque(changed)
    while q:
        v = q.popleft()
        for w in dependents[v]:
            if w not in dirty:
                dirty.add(w)
                q.append(w)
    return [v for v in dependency_order(deps) if v in dirty]


def transitive_reduction(deps):
    """去掉"可以由别的路径推出来"的依赖：如果 v 依赖 d，同时 v 还经过别的节点间接依赖 d，这条直接依赖就是多余的。
    去掉以后合法顺序的集合完全不变，画图时箭头少很多。O(V·(V+E))，只用于小图。"""
    nodes = all_nodes(deps)
    reach = {}
    def below(v):                                     # v 直接或间接依赖的所有节点
        if v not in reach:
            out = set()
            for d in deps.get(v, ()):
                out.add(d)
                out |= below(d)
            reach[v] = out
        return reach[v]
    red = {}
    for v in nodes:
        ds = deps.get(v, set())
        indirect = set().union(*(below(d) for d in ds)) if ds else set()
        red[v] = {d for d in ds if d not in indirect}
    return red


def count_orders(deps):
    """一共有多少种合法顺序。对"已输出的节点集合"做动态规划（集合用二进制位表示），O(2^V · V)，只能算小图。"""
    nodes = all_nodes(deps)
    idx = {v: i for i, v in enumerate(nodes)}
    need = [0] * len(nodes)                          # need[i]：节点 i 的依赖组成的位集合
    for v, ds in deps.items():
        for d in ds:
            need[idx[v]] |= 1 << idx[d]
    @lru_cache(None)
    def ways(done):
        if done == (1 << len(nodes)) - 1:
            return 1
        return sum(ways(done | 1 << i) for i in range(len(nodes))
                   if not done >> i & 1 and need[i] & done == need[i])
    return ways(0)


class DynamicTopo:
    """依赖一条一条加进来时，维护一个合法顺序（Pearce–Kelly 算法）。

    ord[v] 是 v 当前的位置。加一条"v 依赖 d"（边 d → v）时：
    - 如果 ord[d] < ord[v]，原顺序仍然合法，什么都不用动；
    - 否则只有位置落在 [ord[v], ord[d]] 之间的节点可能要动：从 v 往前（沿"依赖我的"）找位置 ≤ ord[d] 的节点 F，
      从 d 往回（沿"我依赖的"）找位置 ≥ ord[v] 的节点 B；如果往前能走到 d，说明加这条边会成环。
      否则把这些节点原来占的位置收集起来，先按原顺序放 B，再按原顺序放 F。
    work 记录一共看了多少条边，用来和"每加一条边就整张图重排"比较。"""

    def __init__(self):
        self.ord, self.out, self.inn = {}, defaultdict(set), defaultdict(set)
        self.work = 0                                 # 一共看了多少条边
        self.moved = 0                                # 一共给多少个节点重新分配了位置

    def add_node(self, v):
        if v not in self.ord:
            self.ord[v] = len(self.ord)

    def add_dependency(self, v, d):
        self.add_node(d)
        self.add_node(v)
        if v == d:
            raise ValueError(f"cycle: {v} 依赖自己")
        if v in self.out[d]:
            return
        lb, ub = self.ord[v], self.ord[d]
        if lb < ub:                                   # v 现在排在 d 前面，违反了新依赖，需要局部重排
            F, stack = {v}, [v]
            while stack:                              # 往前：所有（间接）依赖 v、且位置不超过 ub 的节点
                u = stack.pop()
                for w in self.out[u]:
                    self.work += 1
                    if w == d:
                        raise ValueError(f"cycle: 加上 {v} 依赖 {d} 会成环")
                    if self.ord[w] <= ub and w not in F:
                        F.add(w)
                        stack.append(w)
            B, stack = {d}, [d]
            while stack:                              # 往回：d（间接）依赖的、且位置不低于 lb 的节点
                u = stack.pop()
                for w in self.inn[u]:
                    self.work += 1
                    if self.ord[w] >= lb and w not in B:
                        B.add(w)
                        stack.append(w)
            moved = sorted(B, key=self.ord.get) + sorted(F, key=self.ord.get)
            slots = sorted(self.ord[u] for u in moved)
            self.moved += len(moved)
            for u, s in zip(moved, slots):
                self.ord[u] = s
        self.out[d].add(v)
        self.inn[v].add(d)

    def order(self):
        return sorted(self.ord, key=self.ord.get)


# ---------------------------------------------------------------- 随机图
def random_dag(n, m, rng):
    """随机 DAG：只允许编号大的依赖编号小的，所以一定无环。节点名 n0, n1, ...；返回字典。"""
    deps = {}
    for _ in range(m):
        a, b = rng.randrange(n), rng.randrange(n)
        if a == b:
            continue
        a, b = max(a, b), min(a, b)
        deps.setdefault(f"n{a}", set()).add(f"n{b}")
    return deps


def shuffled_dag(deps, rng):
    """把节点名随机打乱，避免"编号小的先出"这种巧合让错误的算法也碰巧对。"""
    nodes = all_nodes(deps)
    perm = nodes[:]
    rng.shuffle(perm)
    ren = dict(zip(nodes, perm))
    return {ren[v]: {ren[d] for d in ds} for v, ds in deps.items()}


if __name__ == "__main__":
    ex = {"p": {"c1", "c2"}, "c1": {"gc1", "gc2"}}
    print(dependency_order(ex), check(ex, dependency_order(ex)))
    for name, d in {"深浅不一": {"p": {"c1", "c2"}, "c1": {"g1"}, "g1": {"h1"}},
                    "共享依赖": {"p": {"c1"}, "q": {"c1"}, "c1": {"g"}}}.items():
        out = user_approach(d)
        print(name, out, check(d, out))
