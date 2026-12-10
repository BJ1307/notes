"""第 38 题：四组数据各自的 R²（一元、带截距）已知，合并后的 R² 能取哪些值。

一元带截距回归的 R² = (样本相关系数)²。平移一组数据不改变它自己的 R²，但会改变合并后的协方差：
    合并协方差 = 组内部分 W + 组间部分 B，
    W = Σ w_g Cov_g(x, y)，B = Σ w_g (x̄_g − x̄)(ȳ_g − ȳ)，w_g = n_g / N。
结论：下界 0 能取到；上界 1 只能无限接近（除非四组的 R² 都等于 1）；[0, 1) 里每个值都能取到。
"""
import numpy as np


def make_group(n, r2, sign=1.0, sx=1.0, sy=1.0, mx=0.0, my=0.0, seed=0):
    """造一组 n 个点，样本相关系数恰好是 sign·sqrt(r2)（所以 R² 恰好是 r2），标准差恰好是 sx、sy。"""
    rng = np.random.default_rng(seed)
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    u -= u.mean(); u /= np.sqrt(u @ u / n)
    v -= v.mean(); v -= (v @ u) / (u @ u) * u; v /= np.sqrt(v @ v / n)     # v 和 u 正交，方差 1
    rho = sign * np.sqrt(r2)
    x = mx + sx * u
    y = my + sy * (rho * u + np.sqrt(1 - rho ** 2) * v)
    return np.column_stack([x, y])


def r2(points):
    x, y = points[:, 0], points[:, 1]
    xc, yc = x - x.mean(), y - y.mean()
    return float((xc @ yc) ** 2 / ((xc @ xc) * (yc @ yc)))


def shifted(groups, shifts):
    return [g + np.asarray(s, float) for g, s in zip(groups, shifts)]


def pooled_r2(groups, shifts=None):
    gs = groups if shifts is None else shifted(groups, shifts)
    return r2(np.vstack(gs))


def decompose(groups):
    """返回 (W_xx, W_yy, W_xy, B_xx, B_yy, B_xy)：合并后的方差、协方差 = 组内 + 组间（都除以 N）。"""
    N = sum(len(g) for g in groups)
    allp = np.vstack(groups); m = allp.mean(0)
    W = np.zeros(3); B = np.zeros(3)
    for g in groups:
        w = len(g) / N
        gc = g - g.mean(0)
        W += w * np.array([gc[:, 0] @ gc[:, 0], gc[:, 1] @ gc[:, 1], gc[:, 0] @ gc[:, 1]]) / len(g)
        d = g.mean(0) - m
        B += w * np.array([d[0] ** 2, d[1] ** 2, d[0] * d[1]])
    return (*W, *B)


def zero_shifts(groups):
    """把每组的中心挪到 (s·a_g, −sign(W_xy)·s·a_g)，a = (1, −1, 1, −1, …)：组间协方差为负（或正），
    选 s 让它正好抵消组内协方差，合并后协方差 = 0，R² = 0。"""
    Wxx, Wyy, Wxy, *_ = decompose([g - g.mean(0) for g in groups])
    k = len(groups)
    N = sum(len(g) for g in groups)
    a = np.array([(-1.0) ** i for i in range(k)])
    w = np.array([len(g) / N for g in groups])
    a = a - w @ a                                                   # 加权中心化，保证组间部分就是 Σ w a²
    q = w @ a ** 2
    if abs(Wxy) < 1e-15:
        return [-g.mean(0) for g in groups]
    s = np.sqrt(abs(Wxy) / q)
    sgn = -np.sign(Wxy)
    return [np.array([s * a_g, sgn * s * a_g]) - g.mean(0) for g, a_g in zip(groups, a)]


def along_line_shifts(groups, t):
    """在 zero_shifts 的基础上，再把第 g 组沿着 y = x 方向挪 t·c_g（c = 0, 1, 2, 3）：t 越大越接近 1。"""
    base = zero_shifts(groups)
    return [b + t * np.array([float(i), float(i)]) for i, b in enumerate(base)]


def shifts_for_target(groups, target, tol=1e-12):
    """[0, 1) 里任意一个目标值：R²(t) 从 0（t=0）连续增加到接近 1，二分找 t。"""
    f = lambda t: pooled_r2(groups, along_line_shifts(groups, t))
    lo, hi = 0.0, 1.0
    while f(hi) < target:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        if hi - lo < tol:
            break
    return along_line_shifts(groups, (lo + hi) / 2)


def same_center_bound(groups):
    """所有组中心相同时：合并 R² ≤ max_g R²_g（柯西–施瓦茨）。返回 (合并 R², 最大组内 R²)。"""
    centered = [g - g.mean(0) for g in groups]
    return pooled_r2(centered), max(r2(g) for g in groups)


def four_groups(r2s=(0.2, 0.5, 0.7, 0.9), sizes=(30, 40, 50, 60), seed=0):
    rng = np.random.default_rng(seed)
    return [make_group(n, r, sign=rng.choice([-1, 1]), sx=rng.uniform(0.5, 2), sy=rng.uniform(0.5, 2),
                       mx=rng.uniform(-3, 3), my=rng.uniform(-3, 3), seed=seed * 10 + i)
            for i, (n, r) in enumerate(zip(sizes, r2s))]
