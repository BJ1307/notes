"""二维单位步长、方向均匀的随机游走：X_n 与 Y_n、|X_n| 与 |Y_n| 的相关系数。只用来核对页面里的推导。"""
from math import pi, sqrt
import numpy as np
from scipy import integrate, special


def mean_distance(n):
    """E[R_n]，R_n = |S_n|。E R_n = ∫₀^∞ (1 − J₀(t)ⁿ)/t² dt，分部积分后 = n ∫₀^∞ J₁(t) J₀(t)ⁿ⁻¹ / t dt。
    n = 1、2 用精确值 1 和 4/π；其余按长度 π 的小段积分到被积函数可以忽略为止。"""
    if n == 1:
        return 1.0
    if n == 2:
        return 4 / pi
    f = lambda t: n * special.j1(t) * special.j0(t) ** (n - 1) / t
    total, a = 0.0, 0.0
    T = 6000.0 if n <= 4 else 600.0
    while a < T:
        piece, _ = integrate.quad(f, a, a + pi, limit=200, epsabs=1e-14, epsrel=1e-12)
        total += piece
        a += pi
    return total


def corr_abs_from_mean(n, m):
    """利用 S_n = R(cos Φ, sin Φ)、Φ 均匀且与 R 独立：
    E|X||Y| = n/π，E|X| = 2m/π，E X² = n/2，所以 Corr = (n/π − 4m²/π²)/(n/2 − 4m²/π²)。"""
    c = 4 / pi ** 2
    return (n / pi - c * m * m) / (n / 2 - c * m * m)


def corr_abs_exact(n):
    return corr_abs_from_mean(n, 1.0 if n == 1 else mean_distance(n))


def corr_sq_exact(n):
    """Corr(X_n², Y_n²) = −1/(4n − 3)（四阶矩直接展开）。"""
    return -1 / (4 * n - 3)


def corr_abs_asymptotic(n):
    """Edgeworth 一阶修正：Corr(|X|, |Y|) ≈ −1/(4(π − 2)n)。"""
    return -1 / (4 * (pi - 2) * n)


def simulate_naive(n_max, paths, seed=0):
    """逐步循环、对路径向量化；返回每个 n = 1…n_max 的样本相关系数。"""
    rng = np.random.default_rng(seed)
    x = np.zeros(paths)
    y = np.zeros(paths)
    out = np.empty(n_max)
    for k in range(n_max):
        th = rng.uniform(0.0, 2 * np.pi, paths)
        x += np.cos(th)
        y += np.sin(th)
        out[k] = np.corrcoef(np.abs(x), np.abs(y))[0, 1]
    return out


def simulate_both(n, paths, seed=0):
    """同一批路径上的两个估计：直接的样本相关，和只用 R 的均值代入公式（Rao–Blackwell）。"""
    rng = np.random.default_rng(seed)
    x = np.zeros(paths)
    y = np.zeros(paths)
    for _ in range(n):
        th = rng.uniform(0.0, 2 * np.pi, paths)
        x += np.cos(th)
        y += np.sin(th)
    naive = np.corrcoef(np.abs(x), np.abs(y))[0, 1]
    rb = corr_abs_from_mean(n, np.hypot(x, y).mean())
    return naive, rb


def corr_rotation_averaged(x, y):
    """把每条路径绕原点旋转一个均匀随机的角度再平均（等于对方向 Φ 积分掉）：
    |X||Y| → R²/π，|X| → 2R/π，X² → R²/2。用样本矩代入相关系数的定义。"""
    r2 = x * x + y * y
    r = np.sqrt(r2)
    exy = r2.mean() / pi
    ex = 2 * r.mean() / pi
    ex2 = r2.mean() / 2
    return (exy - ex * ex) / (ex2 - ex * ex)


def simulate_all(n_max, paths, seed=0):
    """同一批路径走 n_max 步；对每个 n 给出直接的样本相关和旋转平均的估计。"""
    rng = np.random.default_rng(seed)
    x = np.zeros(paths)
    y = np.zeros(paths)
    naive = np.empty(n_max)
    rot = np.empty(n_max)
    for k in range(n_max):
        th = rng.uniform(0.0, 2 * np.pi, paths)
        x += np.cos(th)
        y += np.sin(th)
        naive[k] = np.corrcoef(np.abs(x), np.abs(y))[0, 1]
        rot[k] = corr_rotation_averaged(x, y)
    return naive, rot


def standard_errors(n_max, paths, reps=50, seed=0):
    """重复 reps 次，估计两种估计量在每个 n 处的标准差（即标准误）。"""
    runs = [simulate_all(n_max, paths, seed + r) for r in range(reps)]
    naive = np.array([a for a, _ in runs])
    rot = np.array([b for _, b in runs])
    return naive.std(axis=0, ddof=1), rot.std(axis=0, ddof=1)
