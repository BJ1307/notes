"""第 18 题：三种 Python 写法和 O(n^2) 暴力解对拍；C++ 两种写法和 Python 一致；大数组溢出检查。"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import inversions as inv  # noqa: E402

FUNCS = [inv.count_inversions, inv.count_inversions_short, inv.count_inversions_bit]


def cases(seed, count=3000):
    rng = random.Random(seed)
    out = [[], [7], [2, 4, 1, 3, 5], [5, 4, 3, 2, 1], [1, 1, 1], [3, 1, 3, 1], list(range(20)), list(range(20, 0, -1))]
    for _ in range(count):
        n = rng.randint(0, 40)
        hi = rng.choice([1, 3, 10, 10**9])
        out.append([rng.randint(-hi, hi) for _ in range(n)])
    return out


def test_examples():
    for f in FUNCS:
        assert f([2, 4, 1, 3, 5]) == 3
        assert f([5, 4, 3, 2, 1]) == 10
        assert f([1, 1, 1]) == 0            # 相等不算逆序
        assert f([]) == 0 and f([42]) == 0


def test_against_brute_force():
    for a in cases(0):
        want = inv.count_inversions_brute(a)
        for f in FUNCS:
            assert f(a) == want, (f.__name__, a)


def test_input_not_modified():
    a = [3, 1, 2]
    for f in FUNCS:
        f(a)
        assert a == [3, 1, 2]


def test_floats_and_strings_work():
    a = [0.5, -1.0, 2.25, 0.5, -3.0]
    s = list("banana")
    for f in FUNCS:
        assert f(a) == inv.count_inversions_brute(a)
        assert f(s) == inv.count_inversions_brute(s)


def test_reversed_large():
    n = 50_000
    a = list(range(n, 0, -1))
    for f in FUNCS:
        assert f(a) == n * (n - 1) // 2


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE / "harness.cpp")
    cs = cases(1, 2000)
    inp = [str(len(cs))] + [f"{len(a)} " + " ".join(map(str, a)) for a in cs]
    out = cpprun.run(exe, "\n".join(inp) + "\n").splitlines()
    for a, line in zip(cs, out):
        x, y = map(int, line.split())
        assert x == y == inv.count_inversions(a)


def test_cpp_count_exceeds_int32():
    exe = cpprun.compile_cpp(HERE / "harness.cpp")
    n = 200_000                                  # n(n-1)/2 ≈ 2e10 > 2^31
    out = cpprun.run(exe, f"1\n{n} " + " ".join(map(str, range(n, 0, -1))) + "\n").split()
    assert int(out[0]) == int(out[1]) == n * (n - 1) // 2


def test_cpp_demo_main():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "inversions.cpp")
    assert cpprun.run(exe).split() == ["3", "3"]
