"""第 26 题：两个实验 p 值相同、样本量差很多，哪个证据更强。

模型（全页都用它）：n 个独立观测，均值 δ、标准差 σ 已知；检验 H0: δ = 0（双侧）。
    样本均值 d̂ ~ N(δ, σ²/n)，z = d̂·√n/σ，p = 2·(1 − Φ(|z|))。
    p 相同 ⇔ |z| 相同；n 越大，同一个 z 对应的效应估计 d̂ = z·σ/√n 越小。
"""
import numpy as np
from scipy.stats import norm


def z_from_p(p):
    """双侧 p 值 → |z|：p = 2·(1 − Φ(z))，所以 z = Φ⁻¹(1 − p/2)。"""
    return norm.isf(np.asarray(p, float) / 2)


def p_from_z(z):
    return 2 * norm.sf(np.abs(z))


def effect_and_ci(z, n, sigma=1.0, level=0.95):
    """效应估计 d̂ = z·σ/√n 和它的置信区间 d̂ ± z_{α/2}·σ/√n。"""
    se = sigma / np.sqrt(n)
    q = norm.isf((1 - level) / 2)
    d = z * se
    return d, d - q * se, d + q * se


def max_likelihood_ratio(z):
    """"最有利于备择"的似然比：把备择假设直接放在 δ = d̂ 上，LR = exp(z²/2)。只和 z 有关，和 n 无关。"""
    return np.exp(np.asarray(z, float) ** 2 / 2)


def likelihood_ratio(z, n, delta, sigma=1.0):
    """具体的备择 δ 对零假设的似然比：
    L(δ)/L(0) = exp( −n(d̂ − δ)²/(2σ²) + n·d̂²/(2σ²) ) = exp( z·δ√n/σ − n·δ²/(2σ²) )。"""
    k = delta * np.sqrt(n) / sigma               # δ 有几个标准误那么大
    return np.exp(z * k - k ** 2 / 2)


def bayes_factor_10(z, n, tau, sigma=1.0):
    """备择假设下 δ ~ N(0, τ²)（"效应一般有多大"的先验）时的贝叶斯因子 BF10 = p(数据|H1) / p(数据|H0)。

    d̂ 在 H0 下 ~ N(0, σ²/n)，在 H1 下 ~ N(0, σ²/n + τ²)。两个正态密度相除：
    BF10 = 1/√(1 + nτ²/σ²) · exp( z²/2 · nτ²/(σ² + nτ²) )。
    z 固定时，n → ∞，前面的 1/√(1 + nτ²/σ²) → 0：这就是 Jeffreys–Lindley 悖论。
    """
    r = n * tau ** 2 / sigma ** 2
    return np.exp(np.asarray(z, float) ** 2 / 2 * r / (1 + r)) / np.sqrt(1 + r)


def posterior_null(bf10, prior_null=0.5):
    """贝叶斯公式：后验几率 = 先验几率 × 贝叶斯因子。返回 P(H0 | 数据)。"""
    prior_odds_h1 = (1 - prior_null) / prior_null
    post_odds_h1 = prior_odds_h1 * bf10
    return 1 / (1 + post_odds_h1)


def sellke_bound(p):
    """Sellke–Bayarri–Berger 下界：对任何"在 0 附近对称、单峰"的先验，BF01 ≥ −e·p·ln p（p < 1/e 时）。
    取倒数就是 BF10 的上界：p = 0.05 时，证据最多是 2.5 : 1。"""
    p = np.asarray(p, float)
    return 1 / (-np.e * p * np.log(p))


def power(delta, n, sigma=1.0, alpha=0.05):
    """真实效应为 δ 时，双侧检验拒绝 H0 的概率。"""
    k = delta * np.sqrt(n) / sigma
    c = norm.isf(alpha / 2)
    return norm.sf(c - k) + norm.cdf(-c - k)


def exaggeration(delta, n, sigma=1.0, alpha=0.05, sims=200000, seed=0):
    """Gelman–Carlin 的 M 型错误：只看显著的结果时，|d̂| 平均是真实 δ 的几倍；以及 S 型错误（方向错）的比例。"""
    rng = np.random.default_rng(seed)
    se = sigma / np.sqrt(n)
    d = rng.normal(delta, se, sims)
    sig = np.abs(d / se) > norm.isf(alpha / 2)
    return np.abs(d[sig]).mean() / abs(delta), np.mean(np.sign(d[sig]) != np.sign(delta))


def simulate_world(n, n_studies=400000, prior_null=0.5, tau=0.3, sigma=1.0, seed=0):
    """很多个研究：一半（prior_null）的效应真是 0，其余的效应 δ ~ N(0, τ²)。
    返回每个研究的 (是否真为零, 真实 δ, z, p)。"""
    rng = np.random.default_rng(seed)
    null = rng.random(n_studies) < prior_null
    delta = np.where(null, 0.0, rng.normal(0, tau, n_studies))
    dhat = rng.normal(delta, sigma / np.sqrt(n))
    z = dhat * np.sqrt(n) / sigma
    return null, delta, z, p_from_z(z)
