"""第 88 题：显著性（significance）和检验力（power）的区别；什么是线性回归的检验力；
样本内 R² 很小、β 却很显著是怎么回事。

  一元回归 y = a + b·x + e。原假设 H0: b = 0。检验统计量 t = b̂ / SE(b̂)，|t| > 临界值就"拒绝 H0"（显著）。
  显著性水平 α = P(拒绝 | H0 成立)：事先选定，比如 5%。
  检验力 1 − β = P(拒绝 | 真实的 b ≠ 0)：取决于效应大小、样本量 n、噪声、α。

  slope_t(x, y)                  斜率、标准误、t
  monte_carlo(n, rho, reps)      重复做 reps 次实验，数一数拒绝了几次；也记下显著时估计的 |b̂| 和符号
  power_normal(n, rho)           正态近似：power ≈ Φ(δ − z) + Φ(−δ − z)，δ = √n · ρ/√(1−ρ²)
  power_exact(n, rho)            精确：t 服从自由度 n−2、非中心参数 δ 的非中心 t 分布
  n_needed(rho)                  80% 检验力、5% 显著性需要的样本量
  min_significant_r2(n)          样本量 n 时，刚好显著的 R²：t² / (t² + n − 2)
随机数用 splitmix64 + Box–Muller，和 C++ 版本相同。
"""
from math import erf, sqrt

import numpy as np

Z975 = 1.959963984540054        # 标准正态的 97.5% 分位数（双侧 5%）
Z80 = 0.8416212335729143        # 标准正态的 80% 分位数

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def normals(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, 2 * n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    u1 = ((z[0::2] >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53
    u2 = (z[1::2] >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def slope_t(x, y):
    """一元回归：斜率 b̂ = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)²；残差方差 s² = Σe²/(n−2)；SE = s/√Σ(x−x̄)²。"""
    dx, dy = x - x.mean(), y - y.mean()
    sxx = dx @ dx
    b = dx @ dy / sxx
    e = dy - b * dx
    se = np.sqrt(e @ e / (len(x) - 2) / sxx)
    return float(b), float(se), float(b / se)


def make_data(n, rho, z):
    """用 2n 个标准正态数造一组数据：x ~ N(0,1)，y = b·x + e，e ~ N(0,1)，b = ρ/√(1−ρ²) 使 corr(x, y) = ρ。"""
    b = rho / np.sqrt(1 - rho * rho)
    x, e = z[:n], z[n:2 * n]
    return x, b * x + e, b


def monte_carlo(n, rho, reps=2000, seed=1, crit=Z975):
    """返回 dict：拒绝的比例（rho = 0 时是第一类错误率，否则是检验力）、真实的 b、
    显著的那些实验里 |b̂| 的平均（赢家诅咒）、显著但符号反了的比例。"""
    z = normals(seed, 2 * n * reps).reshape(reps, 2 * n)
    rej, bhat_sig, sign_err = 0, [], 0
    b_true = rho / np.sqrt(1 - rho * rho)
    for r in range(reps):
        x, y, _ = make_data(n, rho, z[r])
        b, se, t = slope_t(x, y)
        if abs(t) > crit:
            rej += 1
            bhat_sig.append(abs(b))
            if rho != 0 and np.sign(b) != np.sign(b_true):
                sign_err += 1
    return {"reject": rej / reps, "b_true": float(b_true), "mean_abs_b_sig": float(np.mean(bhat_sig)) if bhat_sig else float("nan"),
            "sign_error": sign_err / max(rej, 1), "n_sig": rej}


def noncentrality(n, rho):
    """δ = √n · ρ/√(1−ρ²)（严格地说是 √(n−2) 附近，n 大时一样）。ρ/√(1−ρ²) 就是 Cohen 的 f。"""
    return sqrt(n) * rho / sqrt(1 - rho * rho)


def power_normal(n, rho, z=Z975):
    d = noncentrality(n, rho)
    return Phi(d - z) + Phi(-d - z)


def power_exact(n, rho, alpha=0.05):
    from scipy import stats
    df = n - 2
    tc = stats.t.ppf(1 - alpha / 2, df)
    d = sqrt(n) * rho / sqrt(1 - rho * rho)
    return float(stats.nct.sf(tc, df, d) + stats.nct.cdf(-tc, df, d))


def n_needed(rho, z_a=Z975, z_b=Z80):
    """δ = z_a + z_b 时检验力正好 80%：n = ((z_a + z_b)/f)²，f² = ρ²/(1−ρ²) = R²/(1−R²)。"""
    f2 = rho * rho / (1 - rho * rho)
    return (z_a + z_b) ** 2 / f2


def min_significant_r2(n, t=Z975):
    """t = r√(n−2)/√(1−r²) 刚好等于临界值时的 r²。"""
    return t * t / (t * t + n - 2)


def big_n_example(n=100_000, rho=0.03, seed=7):
    """样本很大、关系很弱：R² 不到 0.1%，t 却接近 10。"""
    x, y, _ = make_data(n, rho, normals(seed, 2 * n))
    b, se, t = slope_t(x, y)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return {"n": n, "b": b, "se": se, "t": t, "R2": r2}



def ar1(n, phi, rng, reps):
    """reps 条长度为 n 的 AR(1) 序列，方差为 1：x_t = φ x_{t−1} + √(1−φ²) e_t。"""
    e = rng.standard_normal((reps, n))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    a = np.sqrt(1 - phi * phi)
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + a * e[:, t]
    return x


def autocorr_size(n=1000, phi=0.5, reps=4000, seed=3, crit=Z975):
    """拓展：x 和 y 相互独立（H0 成立），但都是 φ 的 AR(1)。普通 t 检验假设样本独立，实际拒绝的比例是多少。
    Bartlett：样本相关系数的方差 ≈ (1 + φ²)/(n(1 − φ²))，比 1/n 大，所以名义 5% 的检验实际更容易拒绝。"""
    rng = np.random.default_rng(seed)
    x, y = ar1(n, phi, rng, reps), ar1(n, phi, rng, reps)
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    r = (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
    t = r * np.sqrt(n - 2) / np.sqrt(1 - r * r)
    infl = sqrt((1 + phi * phi) / (1 - phi * phi))
    return float(np.mean(np.abs(t) > crit)), 2 * Phi(-crit / infl), n * (1 - phi * phi) / (1 + phi * phi)

if __name__ == "__main__":
    print("H0 成立（ρ = 0）时的拒绝率：", monte_carlo(100, 0.0)["reject"])
    for n, rho in [(100, 0.1), (100, 0.2), (400, 0.1), (1000, 0.05)]:
        mc = monte_carlo(n, rho)
        print(n, rho, "模拟", mc["reject"], " 正态近似", round(power_normal(n, rho), 4), " 精确", round(power_exact(n, rho), 4),
              " 显著时 |b̂| 平均", round(mc["mean_abs_b_sig"], 4), " 真实 b", round(mc["b_true"], 4), " 符号错", round(mc["sign_error"], 3))
    for r2 in (0.001, 0.01, 0.05):
        print("R² =", r2, " 需要 n ≈", round(n_needed(sqrt(r2))))
    print("n = 10 万时刚好显著的 R²：", min_significant_r2(100_000))
    print(big_n_example())
