"""测试集 R² 很负：分解公式、五个合成的"事故现场"、岭回归路径。"""
import numpy as np

from r2debug_exam import diagnose, r2


def decompose(y, p):
    """R² = 2ck − k² − b²：c 是预测和真值的相关系数，k 是两者标准差之比，b² 是平均偏差的平方除以方差。"""
    c = np.corrcoef(p, y)[0, 1]
    k = p.std() / y.std()
    b2 = (y.mean() - p.mean()) ** 2 / y.var()
    return c, k, b2, 2 * c * k - k * k - b2


def ols(X, y, intercept=True):
    A = np.c_[np.ones(len(X)), X] if intercept else X
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return (lambda Z: np.c_[np.ones(len(Z)), Z] @ b) if intercept else (lambda Z: Z @ b), b


def base_data(m, n, rng, beta=None, noise=1.0, corr=0.0, mean_y=0.0):
    """特征两两相关系数为 corr 的正态特征，y = 常数 + Xβ + 噪声。"""
    beta = np.r_[np.ones(3), np.zeros(n - 3)] * 0.5 if beta is None else beta
    C = np.full((n, n), corr) + (1 - corr) * np.eye(n)
    L = np.linalg.cholesky(C)
    X = rng.standard_normal((m, n)) @ L.T
    y = mean_y + X @ beta + noise * rng.standard_normal(m)
    return X, y


def scenario(name, seed=0):
    """返回 (Xtr, ytr, Xte, yte, 使用者原来怎么拟合, 一句话说明)。"""
    rng = np.random.default_rng(seed)
    if name == "ill":           # 特征多、样本少、高度共线
        Xtr, ytr = base_data(40, 30, rng, corr=0.95)
        Xte, yte = base_data(2000, 30, rng, corr=0.95)
        return Xtr, ytr, Xte, yte, dict(intercept=True), "训练 40 行、30 个两两相关 0.95 的特征"
    if name == "nointercept":   # y 的均值很大，模型没有截距
        Xtr, ytr = base_data(500, 5, rng, mean_y=5.0)
        Xte, yte = base_data(2000, 5, rng, mean_y=5.0)
        return Xtr, ytr, Xte, yte, dict(intercept=False), "y 的均值是 5，模型不带截距"
    if name == "yshift":        # 测试期整体水平变了
        Xtr, ytr = base_data(500, 5, rng)
        Xte, yte = base_data(2000, 5, rng)
        yte = yte + 2.0
        return Xtr, ytr, Xte, yte, dict(intercept=True), "测试期 y 整体上移 2（目标漂移）"
    if name == "extrap":        # 真实关系是弯的，测试期 x 跑到训练没见过的区域
        x = rng.uniform(-1, 1, 500); xt = rng.uniform(1.5, 2.5, 2000)
        Xtr = np.c_[x, rng.standard_normal((500, 4))]; Xte = np.c_[xt, rng.standard_normal((2000, 4))]
        ytr = x ** 2 + 0.3 * rng.standard_normal(500); yte = xt ** 2 + 0.3 * rng.standard_normal(2000)
        return Xtr, ytr, Xte, yte, dict(intercept=True), "y = x² + 噪声，训练 x 在 [−1, 1]，测试 x 在 [1.5, 2.5]"
    if name == "units":         # 测试集一个特征换了单位
        Xtr, ytr = base_data(500, 5, rng)
        Xte, yte = base_data(2000, 5, rng)
        Xte = Xte.copy(); Xte[:, 0] *= 100
        return Xtr, ytr, Xte, yte, dict(intercept=True), "测试集第 1 个特征的单位变了（乘了 100）"
    if name == "misaligned":    # 测试集的 y 和 X 错了行
        Xtr, ytr = base_data(500, 5, rng, noise=0.5)
        Xte, yte = base_data(2000, 5, rng, noise=0.5)
        yte = np.roll(yte, 1)
        return Xtr, ytr, Xte, yte, dict(intercept=True), "测试集的 y 比 X 错开了一行"
    raise ValueError(name)


SCENARIOS = ["ill", "nointercept", "yshift", "extrap", "units", "misaligned"]
LABELS = {"ill": "病态、样本少", "nointercept": "没有截距", "yshift": "目标漂移", "extrap": "外推到没见过的区域", "units": "单位不一致", "misaligned": "行错位"}


def user_r2(name, seed=0):
    Xtr, ytr, Xte, yte, how, _ = scenario(name, seed)
    f, b = ols(Xtr, ytr, **how)
    return r2(ytr, f(Xtr)), r2(yte, f(Xte)), decompose(yte, f(Xte)), np.linalg.norm(b[1:] if how["intercept"] else b)


def ridge_path(name, lams, seed=0):
    Xtr, ytr, Xte, yte, _, _ = scenario(name, seed)
    rep = diagnose(Xtr, ytr, Xte, yte, lams=lams)
    return np.array([rep[l]["r2_test"] for l in lams]), np.array([rep[l]["norm"] for l in lams]), rep["r2_const"]
