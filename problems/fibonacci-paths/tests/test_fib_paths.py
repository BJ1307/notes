"""第 47 题：DP 与暴力一致、有环时的简单路径、溢出；C++ 与 Python 一致。"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import fib_paths as F  # noqa: E402

MOD = 10 ** 9 + 7


def random_dag(rng, n, m):
    perm = list(range(n)); rng.shuffle(perm)
    pos = {v: i for i, v in enumerate(perm)}
    E = set()
    for _ in range(m):
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            E.add((a, b) if pos[a] < pos[b] else (b, a))
    return sorted(E)


def test_example():
    ex = F.EXAMPLE
    assert F.count_dag(ex["n"], ex["value"], ex["edges"]) == 19 == F.brute(ex["n"], ex["value"], ex["edges"])
    assert len(F.all_paths(ex["n"], ex["edges"])) == 26


def test_random_dags_all_methods_agree():
    rng = random.Random(1)
    for _ in range(2000):
        n = rng.randint(1, 8)
        vals = [rng.randint(-3, 3) for _ in range(n)]
        E = random_dag(rng, n, rng.randint(0, 16))
        b = F.brute(n, vals, E)
        assert F.count_dag(n, vals, E) == b == F.count_dag_naive(n, vals, E) == F.count_simple_bitmask(n, vals, E)


def test_cycles():
    rng = random.Random(2)
    for _ in range(500):
        n = rng.randint(2, 6)
        vals = [rng.randint(-2, 2) for _ in range(n)]
        E = sorted({(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(1, 12))} - {(i, i) for i in range(n)})
        assert F.count_simple_bitmask(n, vals, E) == F.brute_simple(n, vals, E)
    try:
        F.count_dag(3, [1, 1, 2], [(0, 1), (1, 2), (2, 0)])
        assert False
    except ValueError:
        pass


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "fib_paths.cpp")
    rng = random.Random(3)
    for _ in range(60):
        n = rng.randint(1, 9)
        vals = [rng.randint(-3, 3) for _ in range(n)]
        E = random_dag(rng, n, rng.randint(0, 20))
        inp = f"{n} {len(E)}\n{' '.join(map(str, vals))}\n" + "".join(f"{u} {v}\n" for u, v in E)
        exact = F.count_dag(n, vals, E)
        out = cpprun.run(exe, "count\n" + inp).split()
        assert int(out[1]) == exact and int(out[3]) == exact % MOD
        assert int(cpprun.run(exe, "brute\n" + inp).split()[1]) == exact
        assert int(cpprun.run(exe, "simple\n" + inp).split()[1]) == exact
    n, v, e = F.layered(200, 3)
    out = cpprun.run(exe, "layered 200 3\n").split()
    assert int(out[-1]) == F.count_dag(n, v, e) % MOD                # 取模的结果对
    assert int(out[-3]) != F.count_dag(n, v, e)                       # 128 位"精确值"已经溢出
