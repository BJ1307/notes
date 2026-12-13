"""报数最高的人付钱（第 226 题）：每人选 0–100 的数，最高的人向其余每人支付“那个人报的数”。
① 一个对手 U[0, 100]：报 x，最高（概率 x/100）时付对手的数（平均 x/2），否则收 x：
   U(x) = x(1 − x/100) − x²/200 = x − 1.5x²/100，最大在 x = 100/3，价值 50/3 ≈ 16.7。
② 再加一个和你一样理性的对手 R：没有纯策略均衡（总想比对方低一点、太低时又想跳高），对称混合均衡在 [a, b] 上，
   a = (200/7)(κ^(−0.6) − κ^(−2))，κ = (10/3)^(5/7)，b = κa：a ≈ 11.94，b ≈ 28.21，每人期望 a ≈ 11.94。
   分布 G(x) = (200/7)(a^(−0.4) x^(−0.6) − a x^(−2))。代码只用来核对。"""
from math import sqrt
import numpy as np


def single(x):
    return x - 1.5 * x * x / 100


KAPPA = (10 / 3) ** (5 / 7)
A = (200 / 7) * (KAPPA ** -0.6 - KAPPA ** -2)
B = KAPPA * A


def G(x):
    """对称均衡里理性对手报数的分布函数。"""
    if x <= A:
        return 0.0
    if x >= B:
        return 1.0
    return (200 / 7) * (A ** -0.4 * x ** -0.6 - A * x ** -2.0)


def payoff_vs_equilibrium(x, grid=200001):
    """对手按 G 报、随机玩家 U[0, 100] 时你报 x 的期望：x − (x/100)(1.5x·G(x) + ∫_0^x y dG)。"""
    ys = np.linspace(A, B, grid)
    Gs = (200 / 7) * (A ** -0.4 * ys ** -0.6 - A * ys ** -2.0)
    dG = np.diff(Gs); ym = (ys[1:] + ys[:-1]) / 2
    mask = ym < x
    part = float((ym[mask] * dG[mask]).sum())
    return x - (x / 100) * (1.5 * x * G(x) + part)


def sample_G(rng, n):
    """用逆变换从 G 里抽样（二分）。"""
    u = rng.random(n)
    lo = np.full(n, A); hi = np.full(n, B)
    for _ in range(60):
        mid = (lo + hi) / 2
        g = (200 / 7) * (A ** -0.4 * mid ** -0.6 - A * mid ** -2.0)
        lo = np.where(g < u, mid, lo); hi = np.where(g < u, hi, mid)
    return (lo + hi) / 2


def simulate(x, trials=400000, seed=1):
    rng = np.random.default_rng(seed)
    y = sample_G(rng, trials); z = rng.uniform(0, 100, trials)
    top = (x > y) & (x > z)
    return float(np.where(top, -(y + z), x).mean())
