"""第 8 题 B：把 X 对 Y 和 Y 对 X 跑反了。"""
import numpy as np
from scipy import stats


def ols(y, x):
    """带截距的一元 OLS：返回 斜率、截距、R²、常规 t 值、常规双侧 p 值、HC0 稳健 t 值。"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    xc, yc = x - x.mean(), y - y.mean()
    b = (xc @ yc) / (xc @ xc)
    a = y.mean() - b * x.mean()
    e = y - a - b * x
    r2 = 1 - (e @ e) / (yc @ yc)
    se = np.sqrt((e @ e) / (n - 2) / (xc @ xc))                       # 常规标准误：残差方差 / Σ(x − x̄)²
    t = b / se
    p = 2 * stats.t.sf(abs(t), n - 2)
    se_hc0 = np.sqrt(np.sum(xc ** 2 * e ** 2)) / (xc @ xc)            # 异方差稳健（HC0）标准误
    return dict(b=b, a=a, r2=r2, t=t, p=p, t_hc0=b / se_hc0)


def recover_from_reverse(d, r2, xbar, ybar):
    """已知 X 对 Y 的斜率 d、R²、两列均值：恢复 Y 对 X 的斜率 b = R²/d 和截距 a = Ȳ − b·X̄。"""
    b = r2 / d
    return b, ybar - b * xbar


def r2_from_t(t, n):
    """一元回归：t² = (n − 2)·R²/(1 − R²)，反解 R² = t²/(t² + n − 2)。"""
    return t ** 2 / (t ** 2 + n - 2)


def make_data(n, r, rng, sx=1.0, sy=1.0, mx=2.0, my=4.0, hetero=0.0):
    """生成一对相关系数约为 r 的 (X, Y)。hetero > 0 时让 Y 的噪声随 |X| 变大（异方差）。"""
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    x = z1
    noise = z2 * (1 + hetero * np.abs(z1))
    noise = noise / noise.std()
    y = r * z1 + np.sqrt(1 - r ** 2) * noise
    return mx + sx * x, my + sy * y


def make_exact(n, xbar, ybar, sx, sy, r, rng):
    """造一份样本统计量"恰好"等于给定值的数据：均值、样本标准差、样本相关系数都精确吻合。
    做法：随机生成两列，各自中心化、标准化；把第二列对第一列做正交化（去掉和第一列相关的部分）；
    再按 y = r·x + √(1 − r²)·z 组合。"""
    x = rng.standard_normal(n); z = rng.standard_normal(n)
    x = (x - x.mean()) / x.std(ddof=1)
    z = z - z.mean()
    z = z - (z @ x) / (x @ x) * x                                      # 和 x 正交
    z = z / z.std(ddof=1)
    y = r * x + np.sqrt(1 - r ** 2) * z
    return xbar + sx * x, ybar + sy * y
