"""第 41 题：闭式解、均值不等式、牛顿法、网格、镜像、变形题；C++ 与 Python 一致。"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import tank as T  # noqa: E402


def test_closed_form_and_terms():
    x, y, h, s = T.optimum()
    assert abs(x ** 3 - 2) < 1e-12 and abs(h - x / 2) < 1e-15 and abs(x * y * h - 1) < 1e-12
    assert abs(s - 3 * 2 ** (2 / 3)) < 1e-12
    a, b, c = T.three_terms(x, y, h)
    assert abs(a - b) < 1e-12 and abs(b - c) < 1e-12


def test_random_boxes_never_beat_optimum():
    rng = random.Random(1)
    best = T.optimum()[3]
    for _ in range(20000):
        x, y = rng.uniform(0.05, 5), rng.uniform(0.05, 5)
        h = 1 / (x * y)
        assert T.area(x, y, h) >= best - 1e-12          # 均值不等式：任何体积为 1 的盒子都不更小
    for k in (0.5, 2, 3):                                # 底面更贵/更便宜的变形
        x, y, h, c = T.optimum(1, k)
        for _ in range(2000):
            a, b = rng.uniform(0.05, 5), rng.uniform(0.05, 5)
            hh = 1 / (a * b)
            assert k * a * b + 2 * a * hh + 2 * b * hh >= c - 1e-12


def test_newton_grid_mirror_and_hessian():
    tr = T.newton(1.0, 1.0)
    assert tr[-1][4] < 1e-12 and abs(tr[-1][1] - 2 ** (1 / 3)) < 1e-12
    gx, gy, gs = T.grid_search()
    assert abs(gx - 1.26) < 1e-9 and abs(gy - 1.26) < 1e-9
    x, _, h, s = T.optimum()
    assert abs(T.closed_area(x, x, 2 * h) - 2 * s) < 1e-12     # 镜像以后面积翻倍
    (a, b), (_, d) = T.hessian(x, x)
    assert a > 0 and a * d - b * b > 0                           # 正定：局部最小


def test_shapes_ordering():
    box = T.optimum()[3]
    cyl = T.cylinder()[2]
    hemi = T.hemisphere()[1]
    assert hemi < cyl < box
    assert abs(T.against_wall()[3] - 3 * 2 ** (1 / 3)) < 1e-12
