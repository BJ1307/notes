"""第 54 题追问：共线性到底会怎样；WLS 能不能比 OLS 更有效。"""
import numpy as np
from scipy import stats


def ols(X, y, w=None, robust=False):
    """带截距的（加权）最小二乘。w 是权重（一般取 1/方差）。返回系数、标准误。"""
    A = np.c_[np.ones(len(y)), X]
    if w is None:
        w = np.ones(len(y))
    Aw = A * w[:, None]
    XtWX_inv = np.linalg.inv(A.T @ Aw)
    b = XtWX_inv @ (Aw.T @ y)
    e = y - A @ b
    if robust:                                             # White：用 e² 代替未知的方差
        meat = (Aw * (e * e)[:, None]).T @ Aw
        V = XtWX_inv @ meat @ XtWX_inv * len(y) / (len(y) - A.shape[1])
    else:
        V = XtWX_inv * (w * e * e).sum() / (len(y) - A.shape[1])
    return b, np.sqrt(np.diag(V))


# ---------- 共线性 ----------


def collinearity(rhos=(0.0, 0.5, 0.9, 0.99), n=200, reps=2000, seed=0):
    """y = 1 + x1 + x2 + ε，corr(x1, x2) = ρ。看系数的波动、变号、单个不显著但联合显著、预测。"""
    rng = np.random.default_rng(seed)
    out = {}
    for rho in rhos:
        b1, s12, flip, indiv_ns_joint_sig, pred_on, pred_off = [], [], 0, 0, [], []
        for _ in range(reps):
            z = rng.standard_normal((n, 2))
            X = np.c_[z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]]
            y = 1 + X[:, 0] + X[:, 1] + 2.0 * rng.standard_normal(n)
            b, se = ols(X, y)
            t = b / se
            e = y - np.c_[np.ones(n), X] @ b
            rss1 = e @ e
            rss0 = ((y - y.mean()) ** 2).sum()
            F = ((rss0 - rss1) / 2) / (rss1 / (n - 3))
            b1.append(b[1]); s12.append(b[1] + b[2])
            flip += b[1] < 0
            indiv_ns_joint_sig += (abs(t[1]) < 1.96 and abs(t[2]) < 1.96 and stats.f.sf(F, 2, n - 3) < 0.05)
            pred_on.append(b[0] + b[1] * 1 + b[2] * rho)              # 在数据常出现的方向上：x1 = 1, x2 = ρ
            pred_off.append(b[0] + b[1] * 1 - b[2] * 1)               # 违背相关结构的点：x1 = 1, x2 = −1
        out[rho] = dict(sd_b1=np.std(b1), theory=2.0 / np.sqrt(n * (1 - rho ** 2)), vif=1 / (1 - rho ** 2),
                        flip=flip / reps, ns_but_joint=indiv_ns_joint_sig / reps, sd_sum=np.std(s12),
                        sd_pred_on=np.std(pred_on), sd_pred_off=np.std(pred_off))
    return out


# ---------- WLS ----------


def hetero_data(rng, n, kind="linear"):
    x = rng.uniform(0.2, 3.0, n)
    sd = {"linear": 0.5 * x, "homo": np.full(n, 0.8)}[kind]   # 误差标准差和 x 成正比 / 恒定
    y = 1 + 2 * x + sd * rng.standard_normal(n)
    return x, y, sd


def wls_compare(kind="linear", n=200, reps=4000, seed=1):
    rng = np.random.default_rng(seed)
    est = {k: [] for k in ("OLS", "WLS：真实权重 1/σ²", "可行 WLS：先估计方差", "WLS：权重弄反（∝ σ²）")}
    cover = {k: 0 for k in ("OLS 普通标准误", "OLS White 标准误", "WLS 真实权重", "可行 WLS", "权重弄反 + 普通标准误", "权重弄反 + White")}
    for _ in range(reps):
        x, y, sd = hetero_data(rng, n, kind)
        X = x[:, None]
        b0, s0 = ols(X, y); _, s0r = ols(X, y, robust=True)
        b1, s1 = ols(X, y, 1 / sd ** 2)
        e = y - np.c_[np.ones(n), X] @ b0                    # 第一步：OLS 残差
        g = np.polyfit(np.log(x), np.log(e * e + 1e-12), 1)  # 第二步：log e² 对 log x 回归，估计方差的形状
        w2 = 1 / np.exp(np.polyval(g, np.log(x)))
        b2, s2 = ols(X, y, w2)
        b3, s3 = ols(X, y, sd ** 2); _, s3r = ols(X, y, sd ** 2, robust=True)
        for k, b in zip(est, (b0, b1, b2, b3)):
            est[k].append(b[1])
        for k, (b, s) in zip(cover, ((b0, s0), (b0, s0r), (b1, s1), (b2, s2), (b3, s3), (b3, s3r))):
            cover[k] += abs(b[1] - 2) < 1.96 * s[1]
    sd = {k: float(np.std(v)) for k, v in est.items()}
    return dict(mean={k: float(np.mean(v)) for k, v in est.items()}, sd=sd,
                eff={k: sd["OLS"] ** 2 / v ** 2 for k, v in sd.items()}, cover={k: v / reps for k, v in cover.items()})


def gls_theory(n=200, reps=200, seed=2):
    """σ ∝ x 时，OLS 和 WLS 斜率方差的理论值（对 x 的抽样求平均）：Var_OLS = Σ(x−x̄)²σ²/(Σ(x−x̄)²)²，Var_WLS = [(A'WA)⁻¹]₁₁。"""
    rng = np.random.default_rng(seed)
    r = []
    for _ in range(reps):
        x, _, sd = hetero_data(rng, n)
        xc = x - x.mean()
        v_ols = (xc ** 2 * sd ** 2).sum() / (xc ** 2).sum() ** 2
        A = np.c_[np.ones(n), x]
        v_wls = np.linalg.inv(A.T @ (A / sd[:, None] ** 2))[1, 1]
        r.append(v_ols / v_wls)
    return float(np.mean(r))


def wls_homo(n=200, reps=2000, seed=3):
    """误差其实是同方差的，却按“σ ∝ x”加权：WLS 反而不如 OLS。"""
    rng = np.random.default_rng(seed)
    b = {"OLS": [], "WLS：误以为 σ ∝ x，权重 1/x²": [], "可行 WLS：先估计方差": []}
    for _ in range(reps):
        x, y, _ = hetero_data(rng, n, "homo")
        X = x[:, None]
        b0, _ = ols(X, y)
        b1, _ = ols(X, y, 1 / x ** 2)
        e = y - np.c_[np.ones(n), X] @ b0
        g = np.polyfit(np.log(x), np.log(e * e + 1e-12), 1)
        b2, _ = ols(X, y, 1 / np.exp(np.polyval(g, np.log(x))))
        for k, v in zip(b, (b0, b1, b2)):
            b[k].append(v[1])
    sd = {k: float(np.std(v)) for k, v in b.items()}
    return {k: (sd[k], sd["OLS"] ** 2 / sd[k] ** 2) for k in sd}
