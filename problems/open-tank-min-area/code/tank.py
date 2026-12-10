"""第 41 题：体积为 1 的无盖鱼缸，表面积最小的尺寸。

记号：底面长 x、宽 y，高 h。无盖鱼缸的表面积 = 底面 xy + 前后两面 2xh + 左右两面 2yh。
约束：体积 xyh = V（题目里 V = 1）。
"""
from math import pi


def area(x, y, h):
    """无盖长方体的表面积：一个底面 + 四个侧面（没有顶面）。"""
    return x * y + 2 * x * h + 2 * y * h


def closed_area(x, y, h):
    """有盖长方体的表面积：六个面。用来验证"镜像"技巧。"""
    return 2 * (x * y + x * h + y * h)


def three_terms(x, y, h):
    """均值不等式里的三项：底面 xy、前后两面 2xh、左右两面 2yh。最优时三项相等。"""
    return x * y, 2 * x * h, 2 * y * h


def optimum(V=1.0, k=1.0):
    """闭式解。k 是底面单位面积的价格相对侧面的倍数（k = 1 就是原题，只算面积）。

    代价 = k·xy + 2xh + 2yh。三项乘积 = 4k·(xyh)^2 = 4k·V^2 是常数，
    由均值不等式，三项相等时和最小：k·xy = 2xh = 2yh  =>  x = y，h = k·x/2。
    代回体积：x·x·(k·x/2) = V  =>  x = (2V/k)^(1/3)。
    """
    x = (2 * V / k) ** (1 / 3)        # 底面边长
    h = k * x / 2                     # 高
    cost = k * x * x + 4 * x * h      # 底面代价 + 四个侧面
    return x, x, h, cost


def reduced(x, y, V=1.0):
    """用体积约束消去 h = V/(xy) 以后的两变量函数：S(x, y) = xy + 2V/y + 2V/x。"""
    return x * y + 2 * V / y + 2 * V / x


def grad(x, y, V=1.0):
    """S(x, y) 的梯度：(∂S/∂x, ∂S/∂y) = (y − 2V/x², x − 2V/y²)。"""
    return y - 2 * V / x ** 2, x - 2 * V / y ** 2


def hessian(x, y, V=1.0):
    """S(x, y) 的二阶导数矩阵 [[S_xx, S_xy], [S_xy, S_yy]]。"""
    return [[4 * V / x ** 3, 1.0], [1.0, 4 * V / y ** 3]]


def newton(x=1.0, y=1.0, V=1.0, steps=8):
    """牛顿法解 ∇S = 0，返回每一步的 (步数, x, y, S, 梯度大小)。

    每一步：解线性方程 H·d = −g（2×2，用克拉默法则），然后 (x, y) += d。
    """
    trace = []
    for it in range(steps + 1):
        gx, gy = grad(x, y, V)
        trace.append((it, x, y, reduced(x, y, V), (gx * gx + gy * gy) ** 0.5))
        (a, b), (c, d) = hessian(x, y, V)
        det = a * d - b * c                      # 行列式；在最优点附近 = 2·2 − 1 = 3 > 0
        dx = (-gx * d + b * gy) / det            # 克拉默法则解 [a b; c d][dx dy]^T = [−gx −gy]^T
        dy = (-a * gy + c * gx) / det
        x, y = x + dx, y + dy
    return trace


def grid_search(V=1.0, lo=0.5, hi=2.5, n=401):
    """暴力：在 [lo, hi]² 的网格上找 S(x, y) 最小的点（不用任何微积分）。"""
    best = None
    for i in range(n):
        x = lo + (hi - lo) * i / (n - 1)
        for j in range(n):
            y = lo + (hi - lo) * j / (n - 1)
            s = reduced(x, y, V)
            if best is None or s < best[2]:
                best = (x, y, s)
    return best


def square_base(x, V=1.0):
    """方形底面（x = y）时的三个量：底面面积 x²、四个侧面 4xh = 4V/x、总面积。"""
    return x * x, 4 * V / x, x * x + 4 * V / x


def shape_ratio(r, V=1.0):
    """方形底面、高与边长之比 h/x = r 时的表面积。用来看"偏离最优比例 1/2 要多付多少面积"。

    h = r·x，体积 r·x³ = V，所以 x = (V/r)^(1/3)，面积 = x² + 4·x·h = x²(1 + 4r)。
    """
    x = (V / r) ** (1 / 3)
    return x, r * x, x * x * (1 + 4 * r)


def cylinder(V=1.0):
    """无盖圆柱：面积 πr² + 2πrh，体积 πr²h = V。最优 h = r，πr³ = V，面积 3πr²。"""
    r = (V / pi) ** (1 / 3)
    return r, r, 3 * pi * r * r


def hemisphere(V=1.0):
    """半球形的碗：体积 (2/3)πr³ = V，面积（只有弯曲的那部分）2πr²。所有形状里最小。"""
    r = (3 * V / (2 * pi)) ** (1 / 3)
    return r, 2 * pi * r * r


def against_wall(V=1.0):
    """靠墙放、背面由墙代替的无盖鱼缸：面积 xy + xh + 2yh（x 沿墙，y 是进深）。

    三项乘积 = 2(xyh)² = 2V²，三项相等时最小：xy = xh = 2yh  =>  y = h，x = 2h。
    代回 2h·h·h = V  =>  h = (V/2)^(1/3)，最小面积 = 3·(2V²)^(1/3)。
    """
    h = (V / 2) ** (1 / 3)
    return 2 * h, h, h, 3 * (2 * V * V) ** (1 / 3)


if __name__ == "__main__":
    x, y, h, s = optimum()
    print(f"x = y = {x:.6f}, h = {h:.6f}, S = {s:.6f}")
    print("三项:", [round(t, 6) for t in three_terms(x, y, h)])
    for row in newton(1.0, 1.0):
        print(row)
