"""第 12 题：三个金标准版本的例子、和"按定义构造"的暴力解对拍、C++ 三个函数和 Python 一致。"""
import itertools
import random
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import square_float as SF  # noqa: E402
import square_fraction as SR  # noqa: E402
import square_int as SI  # noqa: E402

H = 3 ** 0.5 / 2


def by_definition(pts):
    """正方形的定义：能把 4 个点排成 q0 q1 q2 q3，使 v = q1 - q0 不为零，q2 = q1 + v 转 90°，q3 = q0 + v 转 90°。"""
    for q in itertools.permutations(pts):
        vx, vy = q[1][0] - q[0][0], q[1][1] - q[0][1]
        if vx == 0 and vy == 0:
            continue
        for rx, ry in ((-vy, vx), (vy, -vx)):
            if q[2] == (q[1][0] + rx, q[1][1] + ry) and q[3] == (q[0][0] + rx, q[0][1] + ry):
                return True
    return False


def rand_quad(rng):
    """一半是真正的正方形（随机平移、旋转到整数格点、打乱顺序），另一半是各种"差一点"的四边形。"""
    x0, y0 = rng.randint(-20, 20), rng.randint(-20, 20)
    a, b = rng.randint(-6, 6), rng.randint(-6, 6)
    kind = rng.choice(["square", "square", "nudge", "rhombus", "rect", "random", "dup"])
    if kind in ("square", "nudge"):
        pts = [(x0, y0), (x0 + a, y0 + b), (x0 + a - b, y0 + b + a), (x0 - b, y0 + a)]
        if kind == "nudge":
            k = rng.randrange(4); pts[k] = (pts[k][0] + rng.choice([-1, 1]), pts[k][1])
    elif kind == "rhombus":
        c, d = rng.choice([(a, b), (b, a), (-a, b)]), (a, -b)
        pts = [(x0, y0), (x0 + c[0], y0 + c[1]), (x0 + c[0] + d[0], y0 + c[1] + d[1]), (x0 + d[0], y0 + d[1])]
    elif kind == "rect":
        k = rng.randint(2, 3)
        pts = [(x0, y0), (x0 + a, y0 + b), (x0 + a - k * b, y0 + b + k * a), (x0 - k * b, y0 + k * a)]
    elif kind == "dup":
        pts = [(x0, y0)] * 2 + [(x0 + a, y0 + b)] * 2
    else:
        pts = [(rng.randint(-2, 2), rng.randint(-2, 2)) for _ in range(4)]
    rng.shuffle(pts)
    return pts


def to_decimal(pts, k):
    """整数坐标除以 10^k，写成 k 位小数的字符串（最后一位可能被扰动）。"""
    s = lambda v: ("-" if v < 0 else "") + f"{abs(v) // 10**k}.{abs(v) % 10**k:0{k}d}"
    return [(s(x), s(y)) for x, y in pts]


def test_examples():
    assert SF.is_square([(0, 0), (1, 1), (1, 0), (0, 1)]) and not SF.is_square([(0, 0), (2, 1), (3, 3), (1, 2)])
    assert not SF.is_square([(0, H + 1), (-0.5, 0), (0.5, 0), (0, H)])
    assert [SR.is_square(p) for p in [[(0.0, 0.0), (0.3, 0.1), (0.2, 0.4), (-0.1, 0.3)],
                                      [(1.25, 0.5), (1.37, 0.75), (1.12, 0.87), (1.0, 0.62)]]] == [True, True]
    assert [SI.is_square(p) for p in [[(0, 0), (1, 1), (1, 0), (0, 1)], [(0, 0), (2, 1), (1, 3), (-1, 2)],
                                      [(0, 0), (2, 1), (3, 3), (1, 2)], [(0, 0), (2, 0), (2, 1), (0, 1)],
                                      [(1, 1)] * 4]] == [True, True, False, False, False]


def test_dart_has_four_equal_and_two_equal():
    """飞镖形：前 4 个距离平方相等、后 2 个相等，但后者不是前者的 2 倍——所以"2 倍"那一条不能省。"""
    p = [(0, H + 1), (-0.5, 0), (0.5, 0), (0, H)]
    d = sorted((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in itertools.combinations(p, 2))
    assert all(abs(x - 1) < 1e-12 for x in d[:4]) and abs(d[4] - d[5]) < 1e-12 and abs(d[4] - 2) > 1


def test_integer_versions_against_definition():
    rng = random.Random(0)
    n_true = 0
    for _ in range(6000):
        pts = rand_quad(rng)
        want = by_definition(pts); n_true += want
        assert SI.is_square(pts) == want
        assert SR.is_square(pts) == want
        assert SF.is_square([(float(x), float(y)) for x, y in pts]) == want
    assert 1500 < n_true < 4500


def test_decimal_inputs():
    rng = random.Random(1)
    for _ in range(3000):
        pts, k = rand_quad(rng), rng.randint(1, 6)
        want = by_definition(pts)
        dec = to_decimal(pts, k)
        fl = [(float(x), float(y)) for x, y in dec]
        assert SR.is_square(fl) == want                     # Fraction(str(x)) 精确还原写出来的小数
        assert SF.is_square(fl) == want                     # 容差版在这些输入上也对


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE / "harness.cpp")
    rng = random.Random(2)
    lines, want = [], []
    for _ in range(3000):
        pts = rand_quad(rng)
        lines.append("I " + " ".join(f"{x} {y}" for x, y in pts)); want.append(SI.is_square(pts))
        k = rng.randint(1, 6); dec = to_decimal(pts, k); fl = [(float(x), float(y)) for x, y in dec]
        lines.append("F " + " ".join(f"{x!r} {y!r}" for x, y in fl)); want.append(SF.is_square(fl))
        lines.append("D " + " ".join(f"{x} {y}" for x, y in dec)); want.append(SR.is_square(fl))
    out = cpprun.run(exe, "\n".join(lines) + "\n").split()
    assert [o == "1" for o in out] == want
