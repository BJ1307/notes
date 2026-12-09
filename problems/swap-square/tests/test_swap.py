"""第 13 题：金标准的例子、和"从 y 一侧枚举 + 开平方"的独立解法对拍、两个 Python 版本一致、C++ 一致。"""
import random
import sys
from math import isqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import swap  # noqa: E402
import swap_combinations as SC  # noqa: E402


def one_swap_variants(s):
    """s 交换一对不同数字、且首位不是 0 的所有结果。"""
    out = set()
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if s[i] != s[j]:
                d = list(s); d[i], d[j] = d[j], d[i]
                if d[0] != "0":
                    out.add("".join(d))
    return out


def all_solutions(x, y):
    """从 y 一侧做：b 是 y 换一次得到的完全平方数，a = √b 又必须是 x 换一次得到的。"""
    xs = str(x)
    return {(isqrt(int(b)), int(b)) for b in one_swap_variants(str(y))
            if isqrt(int(b)) ** 2 == int(b) and str(isqrt(int(b))) in one_swap_variants(xs)}


def make_case(rng):
    if rng.random() < 0.15:                                   # 完全随机：几乎总是无解
        return rng.randint(10, 10**8), rng.randint(100, 10**15)
    while True:
        a = rng.randint(10, 10 ** rng.randint(2, 12))
        xs = one_swap_variants(str(a)); ys = one_swap_variants(str(a * a))
        if xs and ys:
            return int(rng.choice(sorted(xs))), int(rng.choice(sorted(ys)))


def test_examples():
    for m in (swap, SC):
        assert m.recover(12345, 9250771041) == -1
        assert m.recover(14325, 9250771041) == (54321, 2950771041) == m.recover(52341, 9250771041)
        assert m.recover(9876543201, "79546105778997104100") == (9876543210, 97546105778997104100)


def test_against_y_side_enumeration():
    rng = random.Random(0)
    n_solved = 0
    for _ in range(3000):
        x, y = make_case(rng)
        sol = all_solutions(x, y)
        got = swap.recover(x, y)
        assert got == SC.recover(x, y)
        if sol:
            assert got in sol; n_solved += 1
        else:
            assert got == -1
    assert n_solved > 2000


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE / "harness.cpp")
    rng = random.Random(1)
    cases = [(12345, 9250771041), (14325, 9250771041), (9876543201, 79546105778997104100)] + \
            [make_case(rng) for _ in range(3000)]
    out = cpprun.run(exe, "".join(f"{x} {y}\n" for x, y in cases)).splitlines()
    for (x, y), line in zip(cases, out):
        r = swap.recover(x, y)
        assert line == ("-1" if r == -1 else f"{r[0]} {r[1]}")
