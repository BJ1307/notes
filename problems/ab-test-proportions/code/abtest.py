"""第 55 题：A 图给 1000 人看、100 人买；B 图给 10000 人看、1250 人买。p_A = p_B 吗？

几种检验（结论一致：在 5% 水平拒绝 p_A = p_B，在 1% 水平不拒绝）：
  two_prop_z      两比例 z 检验（原假设下合并比例算标准误）
  wald_ci         差的 95% 置信区间（不合并）
  chi_square      2×2 列联表卡方检验（= z²），以及 Yates 连续性修正
  fisher_exact    Fisher 精确检验：固定边际，超几何分布
  bayes_prob      贝叶斯：均匀先验下 P(p_B > p_A)，网格数值积分
模拟（随机数 splitmix64，固定种子；二项分布用“逆累积分布”抽样，一次一个均匀数）：
  simulate        原假设下的误报率、备择假设下的检验力
  peeking         每来一批数据就看一次 p 值、一显著就停：误报率涨到多少
"""
from bisect import bisect_left
from math import erf, exp, lgamma, log, sqrt

import numpy as np

N_A, K_A, N_B, K_B = 1000, 100, 10000, 1250
Z975 = 1.959963984540054          # 标准正态的 97.5% 分位数

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)


def phi(z):
    """标准正态分布函数 Φ(z)。"""
    return 0.5 * (1 + erf(z / sqrt(2)))


def two_sided_p(z):
    return 2 * (1 - phi(abs(z)))


# ---------- 1. 两比例 z 检验 ----------

def two_prop_z(ka=K_A, na=N_A, kb=K_B, nb=N_B):
    """原假设 p_A = p_B = p 时，p 的最好估计是合并比例 p̂ = (k_A + k_B)/(n_A + n_B)。

    p̂_B − p̂_A 的标准误 = √(p̂(1 − p̂)(1/n_A + 1/n_B))，z = 差 / 标准误。
    """
    pa, pb = ka / na, kb / nb
    pool = (ka + kb) / (na + nb)
    se = sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    z = (pb - pa) / se
    return dict(pa=pa, pb=pb, diff=pb - pa, pool=pool, se=se, z=z, p=two_sided_p(z), p_one=1 - phi(z))


def wald_ci(ka=K_A, na=N_A, kb=K_B, nb=N_B, z=Z975):
    """差的置信区间：不假设两者相等，各用自己的比例算方差。"""
    pa, pb = ka / na, kb / nb
    va, vb = pa * (1 - pa) / na, pb * (1 - pb) / nb
    se = sqrt(va + vb)
    d = pb - pa
    return dict(se=se, lo=d - z * se, hi=d + z * se, va=va, vb=vb, z=d / se, p=two_sided_p(d / se))


def wilson(k, n, z=Z975):
    """单个比例的 Wilson 区间（比 p̂ ± z√(p̂(1−p̂)/n) 在小样本、极端比例时更准）。"""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def lift_ci(ka=K_A, na=N_A, kb=K_B, nb=N_B, z=Z975):
    """相对提升 p_B/p_A − 1 的区间：对 log(p_B/p_A) 用 delta 方法，Var ≈ (1−p_A)/(n_A p_A) + (1−p_B)/(n_B p_B)。"""
    pa, pb = ka / na, kb / nb
    lr = log(pb / pa)
    se = sqrt((1 - pa) / (na * pa) + (1 - pb) / (nb * pb))
    return exp(lr) - 1, exp(lr - z * se) - 1, exp(lr + z * se) - 1


# ---------- 2. 卡方检验 ----------

def chi_square(ka=K_A, na=N_A, kb=K_B, nb=N_B, yates=False):
    """2×2 表 [[买, 没买] × [A, B]]。期望频数 = 行和 × 列和 / 总数，χ² = Σ (|观测 − 期望| − c)² / 期望。"""
    obs = np.array([[ka, na - ka], [kb, nb - kb]], dtype=float)
    row, col, tot = obs.sum(axis=1), obs.sum(axis=0), obs.sum()
    exp_ = np.outer(row, col) / tot
    c = 0.5 if yates else 0.0
    chi2 = float((((np.abs(obs - exp_) - c) ** 2) / exp_).sum())
    p = two_sided_p(sqrt(chi2))                        # 自由度 1 的卡方 = 标准正态的平方
    return dict(obs=obs, exp=exp_, chi2=chi2, p=p)


# ---------- 3. Fisher 精确检验 ----------

def log_choose(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def hypergeom_pmf(N=N_A + N_B, K=K_A + K_B, n=N_A):
    """固定"总共 K 人买、A 组有 n 人"，A 组买的人数 X 的分布：P(X = k) = C(K, k)C(N−K, n−k)/C(N, n)。"""
    lo, hi = max(0, n - (N - K)), min(K, n)
    ks = list(range(lo, hi + 1))
    lc = log_choose(N, n)
    return ks, [exp(log_choose(K, k) + log_choose(N - K, n - k) - lc) for k in ks]


def fisher_exact(ka=K_A):
    """双侧 p 值：所有"和观测到的结果一样不可能或更不可能"的 k 的概率之和。也返回单侧（A 买得少）的 p 值。"""
    ks, pm = hypergeom_pmf()
    p_obs = pm[ks.index(ka)]
    two = sum(p for p in pm if p <= p_obs * (1 + 1e-7))
    one = sum(p for k, p in zip(ks, pm) if k <= ka)
    mean = N_A * (K_A + K_B) / (N_A + N_B)
    return dict(p_two=two, p_one=one, p_obs=p_obs, mean=mean)


# ---------- 4. 贝叶斯 ----------

def bayes_prob(ka=K_A, na=N_A, kb=K_B, nb=N_B, grid=300_000, top=0.3):
    """均匀先验 Beta(1, 1)，后验 p_A ~ Beta(1 + k_A, 1 + n_A − k_A)，p_B 同理。

    P(p_B > p_A) = ∫ f_A(a)·(1 − F_B(a)) da，在 [0, top] 上用等距网格（中点）求和。
    """
    dx = top / grid
    x = (np.arange(grid) + 0.5) * dx

    def pdf(a, b):
        lp = (a - 1) * np.log(x) + (b - 1) * np.log1p(-x)
        w = np.exp(lp - lp.max())
        return w / (w.sum() * dx)

    fa = pdf(1 + ka, 1 + na - ka)
    fb = pdf(1 + kb, 1 + nb - kb)
    Fb = np.cumsum(fb) * dx                           # F_B 在每个网格点右端的值（近似）
    return float((fa * (1 - Fb)).sum() * dx)


# ---------- 5. 样本量、检验力、分配 ----------

def power(pa, pb, na, nb, z=Z975):
    """真实比例为 pa、pb 时，双侧 5% 检验拒绝原假设的概率（正态近似，忽略反方向那一侧）。"""
    se1 = sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    pool = (na * pa + nb * pb) / (na + nb)
    se0 = sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    return phi((abs(pb - pa) - z * se0) / se1)


def n_equal(pa, pb, power_=0.8, z=Z975):
    """两组人数相同时，达到给定检验力每组需要多少人：n = (z_{α/2}√(2p̄(1−p̄)) + z_β√(pa(1−pa) + pb(1−pb)))² / (pb − pa)²。"""
    zb = {0.8: 0.8416212335729143, 0.9: 1.2815515655446004}[power_]
    pbar = (pa + pb) / 2
    return (z * sqrt(2 * pbar * (1 - pbar)) + zb * sqrt(pa * (1 - pa) + pb * (1 - pb))) ** 2 / (pb - pa) ** 2


def na_needed(pa, pb, nb, power_=0.8):
    """B 组固定 nb 人时，A 组至少要多少人才能达到给定检验力（逐个试）。"""
    for na in range(100, 200_000, 10):
        if power(pa, pb, na, nb) >= power_:
            return na
    return None


# ---------- 6. 模拟 ----------

def splitmix64(seed, n):
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * GOLDEN
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        return z ^ (z >> np.uint64(31))


def uniforms(seed, n):
    """(0, 1] 上的均匀数。"""
    return ((splitmix64(seed, n) >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53


def binom_cdf(n, p):
    """二项分布 Binomial(n, p) 的累积分布表 [P(X ≤ 0), ..., P(X ≤ n)]，逐项累加。"""
    out, c = [], 0.0
    lp, lq = log(p), log(1 - p)
    for k in range(n + 1):
        c += exp(log_choose(n, k) + k * lp + (n - k) * lq)
        out.append(c)
    return out


def draw(cdf, u):
    """逆累积分布抽样：最小的 k 使 P(X ≤ k) ≥ u。u 落在累积误差之外时取最大值。"""
    k = bisect_left(cdf, u)
    return min(k, len(cdf) - 1)


def z_pooled(ka, na, kb, nb):
    pool = (ka + kb) / (na + nb)
    if pool <= 0 or pool >= 1:
        return 0.0
    return (kb / nb - ka / na) / sqrt(pool * (1 - pool) * (1 / na + 1 / nb))


def simulate(pa, pb, reps, seed, na=N_A, nb=N_B):
    """每次抽 k_A ~ Bin(na, pa)、k_B ~ Bin(nb, pb)，做合并 z 检验，返回拒绝比例。"""
    ca, cb = binom_cdf(na, pa), binom_cdf(nb, pb)
    u = uniforms(seed, 2 * reps)
    rej = 0
    for r in range(reps):
        ka, kb = draw(ca, u[2 * r]), draw(cb, u[2 * r + 1])
        rej += abs(z_pooled(ka, na, kb, nb)) > Z975
    return rej / reps


def peeking(p, reps, seed, looks=10, crit=Z975):
    """原假设成立（两组都是 p）。每次新来 A 100 人、B 1000 人，看一次检验，|z| 超过 crit 就宣布胜利。"""
    ca, cb = binom_cdf(N_A // looks, p), binom_cdf(N_B // looks, p)
    u = uniforms(seed, 2 * reps * looks)
    rej_any = rej_last = 0
    first_hit = [0] * looks
    idx = 0
    for _ in range(reps):
        ka = kb = 0
        hit = False
        for j in range(looks):
            ka += draw(ca, u[idx]); kb += draw(cb, u[idx + 1]); idx += 2
            sig = abs(z_pooled(ka, (j + 1) * (N_A // looks), kb, (j + 1) * (N_B // looks))) > crit
            if sig and not hit:
                hit = True
                first_hit[j] += 1
        rej_any += hit
        rej_last += sig
    return rej_any / reps, rej_last / reps, first_hit


if __name__ == "__main__":
    print(two_prop_z())
    print(wald_ci())
    print(wilson(K_A, N_A), wilson(K_B, N_B), lift_ci())
    print(chi_square()["chi2"], chi_square(yates=True))
    print(fisher_exact())
    print(bayes_prob())
    print(power(0.10, 0.125, N_A, N_B), n_equal(0.10, 0.125), na_needed(0.10, 0.125, N_B))
    p0 = (K_A + K_B) / (N_A + N_B)
    print(simulate(p0, p0, 20000, 7), simulate(0.10, 0.125, 20000, 8), peeking(p0, 20000, 9))
