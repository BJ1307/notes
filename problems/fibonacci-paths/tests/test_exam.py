"""第 47 题考场版：Python 和 C++ 都和暴力一致；重边去重；有环返回 -1。"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import fib_paths as P  # noqa: E402
import fib_paths_exam as E  # noqa: E402

MOD = 1_000_000_007


def random_dag(rng, n, m, vmax):
    perm = list(range(n)); rng.shuffle(perm)
    edges = set()
    while len(edges) < m:
        a, b = sorted(rng.sample(range(n), 2))
        edges.add((perm[a], perm[b]))
    return [rng.randint(0, vmax) for _ in range(n)], sorted(edges)


def fmt(n, val, edges):
    return f"{n} {len(edges)}\n" + " ".join(map(str, val)) + "\n" + "\n".join(f"{u} {v}" for u, v in edges) + "\n"


def test_exam_python_and_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "fib_paths_exam.cpp")
    rng = random.Random(0)
    for _ in range(80):
        n = rng.randint(2, 8)
        m = rng.randint(1, n * (n - 1) // 2)
        val, edges = random_dag(rng, n, m, 4)
        truth = P.brute(n, val, edges)
        assert E.count_fib_paths(n, val, edges) == truth
        dup = edges + edges[: rng.randint(0, len(edges))]        # 加几条重边：结果不变
        assert E.count_fib_paths(n, val, dup) == truth
        assert int(cpprun.run(exe, fmt(n, val, dup))) == truth % MOD
    assert E.count_fib_paths(2, [1, 1], [(0, 1), (1, 0)]) == -1
    assert int(cpprun.run(exe, "2 2\n1 1\n0 1\n1 0\n")) == -1
