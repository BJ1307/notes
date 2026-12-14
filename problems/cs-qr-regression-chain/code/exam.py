"""考场版：闭式解、岭回归、VIF、坐标下降的 Lasso（软阈值）、n − 1。"""
import numpy as np

rng = np.random.default_rng(0); n = 200
z = rng.standard_normal(n)
X = np.column_stack([z, 0.95 * z + 0.31 * rng.standard_normal(n), rng.standard_normal(n)])
X = (X - X.mean(0)) / X.std(0); y = X @ [1.0, 0.0, -0.8] + rng.standard_normal(n); y -= y.mean()

ols = np.linalg.solve(X.T @ X, X.T @ y)                       # (XᵀX)⁻¹Xᵀy，用 solve 不用 inv
ridge = np.linalg.solve(X.T @ X + 10 * np.eye(3), X.T @ y)    # (XᵀX + λI)⁻¹Xᵀy
vif = np.diag(np.linalg.inv(np.corrcoef(X, rowvar=False)))    # VIF = 相关矩阵之逆的对角线
print("OLS", ols.round(3), " 岭", ridge.round(3), " VIF", vif.round(1))

def lasso(X, y, lam, iters=500):
    b = np.zeros(X.shape[1]); r = y.copy(); c = (X ** 2).mean(0)
    for _ in range(iters):
        for j in range(len(b)):
            z = X[:, j] @ r / len(y) + c[j] * b[j]             # 只看第 j 个坐标的一维问题
            new = np.sign(z) * max(abs(z) - lam, 0) / c[j]      # 软阈值：|z| ≤ λ 时直接是 0
            r -= X[:, j] * (new - b[j]); b[j] = new
    return b
print("Lasso λ=0.1", lasso(X, y, 0.1).round(4))

x = rng.standard_normal((100_000, 3)); ss = ((x - x.mean(1, keepdims=True)) ** 2).sum(1)
print("n = 3：除以 n 的平均", (ss / 3).mean().round(3), "，除以 n − 1", (ss / 2).mean().round(3))
