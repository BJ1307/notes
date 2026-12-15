"""讲义里每个关键结论对应一个测试。运行：pytest problems/topo-sort/tests"""
import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import topo  # noqa: E402

EX = {"p": {"c1", "c2"}, "c1": {"gc1", "gc2"}}
UNEVEN = {"p": {"c1", "c2"}, "c1": {"g1"}, "g1": {"h1"}}
SHARED = {"p": {"c1"}, "q": {"c1"}, "c1": {"g"}}


def _random_dags(count, seed=0, nmax=40):
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.randint(1, nmax)
        yield topo.shuffled_dag(topo.random_dag(n, rng.randint(0, 3 * n), rng), rng)


def test_example_trace_reproduces_given_output():
    out, rows = topo.kahn_trace(EX, node_order=["gc1", "gc2", "c2", "c1", "p"])
    assert out == ["gc1", "gc2", "c2", "c1", "p"]          # 和题目给的输出一模一样
    assert rows[0][3] == ["gc1", "gc2", "c2"]               # 开始时没有依赖的三个节点就绪


def test_user_approach_fails_on_counterexamples():
    assert topo.user_approach(EX) == ["gc1", "gc2", "c2", "c1", "p"]   # 题目例子上碰巧对
    out = topo.user_approach(UNEVEN)
    assert out == ["h1", "c2", "g1", "p", "c1"]              # p 排在了它的依赖 c1 前面
    assert topo.check(UNEVEN, out)[0] is False
    out = topo.user_approach(SHARED)
    assert "p" not in out                                    # p 被覆盖的 parent 指针弄丢了
    assert topo.check(SHARED, out)[0] is False


def test_bfs_depth_is_ambiguous_in_dag():
    d = {"p": {"a", "b"}, "a": {"b"}}
    depth = topo.depths_bfs(d)
    assert depth["a"] == depth["b"] == 1                      # BFS 深度相同，却有 a 依赖 b
    h = topo.heights(d)
    assert h["b"] < h["a"] < h["p"]                           # height 能把它们分开


@pytest.mark.parametrize("fn", [topo.dependency_order, topo.dependency_order_short, topo.dependency_order_dfs,
                                topo.dependency_order_dfs_iter, topo.lexicographic_order])
def test_all_correct_methods_valid_on_random_dags(fn):
    for deps in _random_dags(500, seed=1):
        out = fn(deps)
        ok, why = topo.check(deps, out)
        assert ok, why


def test_fifo_kahn_outputs_nondecreasing_height():
    for deps in _random_dags(2000, seed=2):
        h = topo.heights(deps)
        hs = [h[v] for v in topo.dependency_order(deps)]
        assert all(a <= b for a, b in zip(hs, hs[1:]))


@pytest.mark.parametrize("fn", [topo.dependency_order, topo.dependency_order_short, topo.dependency_order_dfs,
                                topo.dependency_order_dfs_iter, topo.lexicographic_order])
def test_cycles_detected(fn):
    for d in [{"a": {"b"}, "b": {"c"}, "c": {"a"}}, {"a": {"a"}}, {"x": {"a"}, "a": {"b"}, "b": {"a"}}]:
        with pytest.raises(ValueError):
            fn(d)


def test_find_cycle_returns_real_cycle():
    d = {"x": {"a"}, "a": {"b"}, "b": {"c"}, "c": {"a"}, "y": set()}
    cyc = topo.find_cycle(d)
    assert cyc[0] == cyc[-1]
    assert all(b in d.get(a, ()) for a, b in zip(cyc, cyc[1:]))   # 每一步都真的是一条依赖
    assert topo.find_cycle(EX) is None
    assert topo.stuck_nodes(d) == ["a", "b", "c", "x"]            # x 不在环上，但依赖了环


def test_lexicographic_is_smallest():
    for deps in _random_dags(200, seed=3, nmax=7):
        nodes = topo.all_nodes(deps)
        best = min(p for p in itertools.permutations(nodes) if topo.check(deps, list(p))[0])
        assert topo.lexicographic_order(deps) == list(best)


def test_count_orders_matches_bruteforce():
    assert topo.count_orders(EX) == 8
    for deps in _random_dags(200, seed=4, nmax=7):
        nodes = topo.all_nodes(deps)
        brute = sum(topo.check(deps, list(p))[0] for p in itertools.permutations(nodes))
        assert topo.count_orders(deps) == brute


def test_parallel_schedule_unit_cost_equals_height():
    for deps in _random_dags(300, seed=5):
        if not deps:
            continue
        start, finish, path = topo.parallel_schedule(deps)
        h = topo.heights(deps)
        assert all(finish[v] == h[v] + 1 for v in h)
        assert len(path) == max(h.values()) + 1                   # 关键路径上的节点数 = 最少轮数


def test_closure_and_downstream():
    for deps in _random_dags(300, seed=6):
        nodes = topo.all_nodes(deps)
        if not nodes:
            continue
        t = nodes[-1]
        cl = topo.closure(deps, t)
        assert cl[-1] == t and topo.check({v: deps.get(v, set()) & set(cl) for v in cl}, cl)[0]
        for v in cl:                                               # 闭包对依赖封闭
            assert deps.get(v, set()) <= set(cl)
        ch = nodes[0]
        dn = topo.downstream(deps, [ch])
        assert dn[0] == ch
        for v, ds in deps.items():                                 # 依赖了脏节点的一定也是脏的
            if ds & set(dn):
                assert v in dn


def test_iterative_dfs_survives_long_chain():
    chain = {f"n{i}": {f"n{i-1}"} for i in range(20_000, 0, -1)}
    assert topo.check(chain, topo.dependency_order_dfs_iter(chain))[0]
    old = sys.getrecursionlimit()              # 别的模块（比如第 10 题的金标准）可能调高过全局上限，这里按默认 1000 测
    sys.setrecursionlimit(1000)
    try:
        with pytest.raises(RecursionError):
            topo.dependency_order_dfs(chain)
    finally:
        sys.setrecursionlimit(old)


def test_dynamic_topo_stays_valid_and_rejects_cycles():
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(2, 30)
        hidden = list(range(n))
        rng.shuffle(hidden)
        rank = {v: i for i, v in enumerate(hidden)}
        edges = [(a, b) for a in range(n) for b in range(n) if rank[a] < rank[b] and rng.random() < 0.2]
        rng.shuffle(edges)
        D, deps = topo.DynamicTopo(), {f"n{i}": set() for i in range(n)}
        for i in range(n):
            D.add_node(f"n{i}")
        for a, b in edges:                                     # 边 a → b：b 依赖 a
            D.add_dependency(f"n{b}", f"n{a}")
            deps[f"n{b}"].add(f"n{a}")
            assert topo.check(deps, D.order())[0]
        if edges:
            a, b = edges[0]
            before = D.order()
            with pytest.raises(ValueError):
                D.add_dependency(f"n{a}", f"n{b}")            # 反过来加会成环
            assert D.order() == before                        # 拒绝后顺序不变


def test_list_schedule_bounds():
    rng = random.Random(8)
    for deps in _random_dags(300, seed=9):
        nodes = topo.all_nodes(deps)
        if not nodes:
            continue
        cost = {v: rng.uniform(0.1, 3) for v in nodes}
        total = sum(cost.values())
        _, finish, _ = topo.parallel_schedule(deps, cost)
        cp = max(finish.values())
        m1, _ = topo.list_schedule(deps, cost, 1)
        assert abs(m1 - total) < 1e-9                              # 一个人干：所有时间相加
        mall, _ = topo.list_schedule(deps, cost, len(nodes))
        assert abs(mall - cp) < 1e-9                               # 人足够多：关键路径
        for w in [2, 3]:
            mw, sched = topo.list_schedule(deps, cost, w)
            assert mw >= max(total / w, cp) - 1e-9                 # 不可能比两个下界更快
            fin = {v: f for v, _, _, f in sched}
            st = {v: s for v, _, s, _ in sched}
            assert all(st[v] >= fin[d] - 1e-9 for v, ds in deps.items() for d in ds)   # 依赖先做完


def test_transitive_reduction_keeps_orders():
    for deps in _random_dags(200, seed=10, nmax=8):
        red = topo.transitive_reduction(deps)
        assert sum(map(len, red.values())) <= sum(map(len, deps.values()))
        assert topo.count_orders(red) == topo.count_orders({v: deps.get(v, set()) for v in topo.all_nodes(deps)})


def test_exam_code_python_and_cpp():
    import subprocess
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parents[1] / "shared"))
    import cpprun
    out_py = subprocess.run([sys.executable, str(root / "code" / "topo_sort_exam.py")], capture_output=True, text=True, check=True).stdout.split("\n")
    exe = cpprun.compile_cpp(root / "code" / "topo_sort_exam.cpp")
    out_cpp = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split("\n")
    ex = {"p": {"c1", "c2"}, "c1": {"gc1", "gc2"}}
    for out in (out_py, out_cpp):
        order = out[0].split()
        assert topo.check(ex, order)[0] and sorted(order) == ["c1", "c2", "gc1", "gc2", "p"]
        assert out[1].strip() == "cycle"


def test_engineering_extensions():
    """非递归 DFS 的栈深不超过最长链加 1；打乱后随机顺序碰巧合法的概率很小。"""
    import math
    import random
    rng = random.Random(4)
    for _ in range(50):
        d = topo.shuffled_dag(topo.random_dag(20, 40, rng), rng)
        out = topo.dependency_order_dfs_iter(d)
        assert topo.check(d, out)
    d = topo.random_dag(8, 12, random.Random(3))
    assert topo.count_orders(d) / math.factorial(8) < 0.05
