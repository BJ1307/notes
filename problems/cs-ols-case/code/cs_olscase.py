"""第 329 题（citsec onsite）：只用 numpy / pandas / matplotlib 做线性回归。

面经里的数据没有给出，这里用一个“模拟数据”复现同样的情形：
x1、x2、x3 是连续变量，x4、x5 是类别变量；真实关系里有 x1 的平方项，没有 x1·x2 的交互项，
噪声很大，所以最好的模型样本外 R² 也只有 0.25 左右。
"""
import numpy as np
import pandas as pd

CAT4 = {"A": 0.0, "B": 0.4, "C": -0.3, "D": 0.8}      # x4 每个类别的真实效应
CAT5 = {"low": 0.0, "mid": 0.2, "high": 0.5}          # x5 每个类别的真实效应
SD5 = {"low": 1.3, "mid": 1.5, "high": 2.0}            # x5 每个类别的噪声标准差（异方差）


def make_data(n=3000, seed=0):
    """模拟数据：y = 0.5 x1 + 0.3 x2 + 0.3 x1² + x4 效应 + x5 效应 + 噪声。
    x3 和 x1 相关但本身没有作用；噪声的大小随 x5 变（x5 = high 时更散），但 x1 的斜率在各类别里相同。"""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = 0.5 * x1 + np.sqrt(0.75) * rng.standard_normal(n)
    x4 = rng.choice(list(CAT4), n)
    x5 = rng.choice(list(CAT5), n, p=[0.5, 0.3, 0.2])
    y = 0.5 * x1 + 0.3 * x2 + 0.3 * x1**2 + pd.Series(x4).map(CAT4).to_numpy() \
        + pd.Series(x5).map(CAT5).to_numpy() + pd.Series(x5).map(SD5).to_numpy() * rng.standard_normal(n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "y": y})
    df["x4"] = pd.Categorical(df.x4, categories=list(CAT4))   # 固定类别顺序：基准类是 A 和 low
    df["x5"] = pd.Categorical(df.x5, categories=list(CAT5))
    return df


def design(df, num=("x1", "x2", "x3"), cat=("x4", "x5"), square=(), inter=(), intercept=True, drop_first=True):
    """把 DataFrame 变成设计矩阵 X。类别变量做 one-hot；有截距时每个类别变量去掉一列（否则共线）。"""
    parts = [df[list(num)].astype(float)]
    for c in square:
        parts.append((df[c] ** 2).rename(f"{c}^2"))
    for a, b in inter:
        if isinstance(df[b].dtype, pd.CategoricalDtype):  # 连续 × 类别：连续变量乘以每一个哑变量（去掉基准类）
            D = pd.get_dummies(df[b], prefix=b, drop_first=True, dtype=float)
            parts.append(D.mul(df[a], axis=0).add_prefix(f"{a}*"))
        else:
            parts.append((df[a] * df[b]).rename(f"{a}*{b}"))
    if cat:
        parts.append(pd.get_dummies(df[list(cat)], drop_first=drop_first, dtype=float))
    X = pd.concat(parts, axis=1)
    if intercept:
        X.insert(0, "const", 1.0)
    return X


def ols(X, y):
    """闭式解：解线性方程组 (XᵀX) β = Xᵀy；同时给出标准误和 t 值。"""
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    n, k = X.shape
    s2 = resid @ resid / (n - k)                        # 残差方差的无偏估计
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return beta, se, beta / se


def r2(y, yhat):
    """R² = 1 − 残差平方和 / 总平方和。"""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def corr2(y, yhat):
    return np.corrcoef(y, yhat)[0, 1] ** 2


def standardize(Xtr, Xte):
    """用训练集的均值和标准差标准化（截距列 const 保持为 1）。"""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    mu[0], sd[0] = 0.0, 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge(X, y, lam):
    """岭回归闭式解：(XᵀX + λD) β = Xᵀy，D 是对角阵、截距那一格是 0（截距不惩罚）。"""
    X, y = np.asarray(X, float), np.asarray(y, float)
    D = np.eye(X.shape[1]); D[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + lam * D, X.T @ y)


def soft(z, t):
    """软阈值：把 z 往 0 拉 t，过了 0 就停在 0。"""
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def lasso(X, y, lam, iters=300):
    """Lasso 的坐标下降：每次只动一个系数，其余固定，这一维的最优解就是一次软阈值。
    目标函数：(1/2n)‖y − Xβ‖² + λ Σ_{j≥1} |β_j|（截距 j = 0 不惩罚）。"""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    beta = np.zeros(k)
    col2 = (X ** 2).sum(0) / n
    r = y - X @ beta
    for _ in range(iters):
        for j in range(k):
            r += X[:, j] * beta[j]                      # 先把第 j 个的贡献加回残差
            z = X[:, j] @ r / n
            beta[j] = z / col2[j] if j == 0 else soft(z, lam) / col2[j]
            r -= X[:, j] * beta[j]
    return beta


def kfold_r2(X, y, fit, k=5, seed=0):
    """k 折交叉验证：每一折用其余数据拟合、在这一折上算 R²，返回平均。fit(Xtr, ytr) 返回 β。"""
    X, y = np.asarray(X, float), np.asarray(y, float)
    idx = np.random.default_rng(seed).permutation(len(y))
    out = []
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        Xtr, Xte = standardize(X[tr], X[f])
        out.append(r2(y[f], Xte @ fit(Xtr, y[tr])))
    return float(np.mean(out))


def ladder(df):
    """面经里的几步：线性 → 加平方项 → 再加交互项；样本内 R²、调整 R²、5 折 R²。"""
    specs = [("线性（x1–x5，类别 one-hot）", {}),
             ("+ x1²", {"square": ("x1",)}),
             ("+ x1² + x1·x5", {"square": ("x1",), "inter": (("x1", "x5"),)}),
             ("+ x1² + x1·x2", {"square": ("x1",), "inter": (("x1", "x2"),)})]
    rows = []
    n = len(df)
    for name, kw in specs:
        X = design(df, **kw)
        b, _, _ = ols(X, df.y)
        R2 = r2(df.y, X.to_numpy() @ b)
        k = X.shape[1]
        adj = 1 - (1 - R2) * (n - 1) / (n - k)
        cv = kfold_r2(X, df.y, lambda A, z: np.linalg.solve(A.T @ A, A.T @ z))
        rows.append((name, k, R2, adj, cv))
    return rows


def vif(X):
    """每一列（除截距）对其余列回归的 R²_j，VIF_j = 1 / (1 − R²_j)。"""
    A = np.asarray(X, float)
    out = {}
    for j, name in enumerate(X.columns):
        if name == "const":
            continue
        others = np.delete(A, j, axis=1)
        b = np.linalg.lstsq(others, A[:, j], rcond=None)[0]
        out[name] = 1 / (1 - r2(A[:, j], others @ b))
    return pd.Series(out)


def influence(X, y):
    """杠杆值 h_ii、标准化残差、Cook 距离。"""
    A, y = np.asarray(X, float), np.asarray(y, float)
    n, k = A.shape
    inv = np.linalg.inv(A.T @ A)
    beta = inv @ A.T @ y
    e = y - A @ beta
    s2 = e @ e / (n - k)
    h = np.einsum("ij,jk,ik->i", A, inv, A)
    std = e / np.sqrt(s2 * (1 - h))
    cook = std ** 2 * h / (k * (1 - h))
    return h, std, cook


def with_outlier(df, x1=4.0, y=-20.0):
    """在数据最后加一行录入错误：x1 很大（杠杆高），y 很离谱。其余列取第一行的值。"""
    row = df.iloc[[0]].copy()
    row["x1"], row["x3"], row["y"] = x1, 0.5 * x1, y
    return pd.concat([df, row], ignore_index=True)


def f_test(Xr, Xu, y):
    """嵌套模型的 F 检验：受约束模型 Xr ⊂ 无约束模型 Xu，检验多出来的 q 列系数是否全为 0。"""
    from scipy.stats import f as fdist
    y = np.asarray(y, float)
    def ssr(X):
        A = np.asarray(X, float)
        b = np.linalg.lstsq(A, y, rcond=None)[0]
        e = y - A @ b
        return e @ e
    n, ku = Xu.shape
    q = ku - Xr.shape[1]
    F = ((ssr(Xr) - ssr(Xu)) / q) / (ssr(Xu) / (n - ku))
    return F, 1 - fdist.cdf(F, q, n - ku)


def slopes_by_category(df, col="x5"):
    """在每个类别里单独回归（x1、x1²、x2、x3、x4 哑变量），返回 x1 的斜率和标准误。"""
    out = {}
    for c in df[col].cat.categories:
        sub = df[df[col] == c]
        X = design(sub, square=("x1",), cat=("x4",))
        b, se, _ = ols(X, sub.y)
        out[c] = (b[1], se[1])
    return out


def true_mean(df):
    """模拟时设定的真实条件均值 f(x)。"""
    return 0.5 * df.x1 + 0.3 * df.x2 + 0.3 * df.x1 ** 2 + df.x4.map(CAT4).astype(float) + df.x5.map(CAT5).astype(float)
