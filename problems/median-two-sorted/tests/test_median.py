"""第 42 题：三种方法和暴力对拍、单调性、常见写错、C++ 一致。"""
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import median as M  # noqa: E402


def random_cases(count, seed=0, vmax=5, lmax=8):
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        m, n = rng.randint(0, lmax), rng.randint(0, lmax)
        if m + n == 0:
            continue
        out.append((sorted(rng.randint(-vmax, vmax) for _ in range(m)), sorted(rng.randint(-vmax, vmax) for _ in range(n))))
    return out


def test_three_methods_match_brute():
    for a, b in random_cases(20000):
        e = M.brute(a, b)
        assert M.median_partition(a, b) == e
        assert M.median_kth(a, b) == e
        assert M.median_by_value(a, b) == e
    for a, b in random_cases(2000, seed=1, vmax=10 ** 9, lmax=40):
        assert M.median_partition(a, b) == M.brute(a, b)


def test_edge_cases():
    assert M.median_partition([], [5]) == 5.0
    assert M.median_partition([1, 3], [2]) == 2.0
    assert M.median_partition([1, 2], [3, 4]) == 2.5
    assert M.median_partition([1, 1, 1], [1, 1]) == 1.0
    assert M.median_partition([2, 5, 9, 12, 14, 20, 23, 27], [1, 4, 6, 7, 8, 10, 11, 13, 16]) == 10.0
    with pytest.raises(ValueError):
        M.median_partition([], [])


def test_predicates_monotone_and_trace():
    for a, b in random_cases(3000, seed=2):
        rows = M.predicates(a, b)
        p = [r[2] for r in rows]; q = [r[3] for r in rows]
        assert p == sorted(p, reverse=True)          # P：先真后假
        assert q == sorted(q)                        # Q：先假后真
        assert any(x and y for x, y in zip(p, q))    # 一定存在合法切口
    tr = []
    M.median_partition([2, 5, 9, 12, 14, 20, 23, 27], [1, 4, 6, 7, 8, 10, 11, 13, 16], tr)
    assert [t["i"] for t in tr] == [4, 1, 2, 3] and tr[-1]["action"] == "找到了"


def test_variants_fail_as_documented():
    cases = random_cases(5000, seed=3)
    assert all(M.median_variant(a, b) == M.brute(a, b) for a, b in cases)
    assert M.median_variant([1, 2], [3, 4, 5], hi_m=False) == "没找到切口"
    assert M.median_variant([-3, -2, -2, -2, 4], [3], swap=False) == 0.5          # 正确答案是 −2
    assert M.median_variant([1, 2], [3, 4], int_avg=True) == 2.0                 # 应该是 2.5
    assert sum(M.median_variant(a, b, half_plus1=False) != M.brute(a, b) for a, b in cases) > 1000


def test_cpp():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "median.cpp")
    out = cpprun.run(exe, "trace\n8 2 5 9 12 14 20 23 27\n9 1 4 6 7 8 10 11 13 16\n")
    steps = [ln for ln in out.splitlines() if ln.startswith("step")]
    assert [int(s.split()[4][2:]) for s in steps] == [4, 1, 2, 3]
    assert "median 10.0" in out and "brute=10.0" in out
    out = cpprun.run(exe, "test 50000 11\n")
    assert "bad 0" in out
    out = cpprun.run(exe, "steps 1000000 1000000\n")
    assert int(out.split()[-1]) <= 21


def test_exam_python_and_cpp():
    import median_exam as E
    cases = [c for c in random_cases(3000, seed=5) if len(c[0]) + len(c[1]) > 0]
    for a, b in cases:
        assert E.median_two(a, b) == M.brute(a, b)
    exe = cpprun.compile_cpp(HERE.parent / "code" / "median_exam.cpp")
    inp = "".join(f"{len(a)} {' '.join(map(str, a))}\n{len(b)} {' '.join(map(str, b))}\n" for a, b in cases[:800])
    out = cpprun.run(exe, inp).split()
    assert [float(v) for v in out] == [float(M.brute(a, b)) for a, b in cases[:800]]

