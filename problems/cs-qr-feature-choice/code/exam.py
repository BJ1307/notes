"""考场版：单变量的斜率、相关、t 值排序一样；两个特征一起的 R² 范围；d ≫ n 时用对偶形式或共轭梯度。"""
import numpy as np

rng = np.random.default_rng(0)
n, p = 17_640, 100                                           # 10 年小时数据 ≈ 252 × 7 × 10 行
X = rng.standard_normal((n, p)); y = X[:, [3, 17]] @ [0.05, -0.03] + rng.standard_normal(n)
X = (X - X.mean(0)) / X.std(0); y = (y - y.mean()) / y.std()
r = X.T @ y / n                                              # 标准化后：斜率 = 相关系数
t = r * np.sqrt((n - 2) / (1 - r ** 2))                      # t 是 |r| 的单调函数
print("按 |r| 排前 3：", np.argsort(-abs(r))[:3], " 按 |t|：", np.argsort(-abs(t))[:3])

r1, r2 = 0.2, 0.1
s = np.sqrt((1 - r1**2) * (1 - r2**2)); g = np.linspace(r1 * r2 - s, r1 * r2 + s, 100_001)[1:-1]
R2 = (r1**2 + r2**2 - 2 * r1 * r2 * g) / (1 - g**2)
print(f"corr(y, ŷ) 的范围：[{np.sqrt(R2.min()):.3f}, {np.sqrt(R2.max()):.3f}]，最小在 corr(x1, x2) = {g[R2.argmin()]:.3f}")

Xb = rng.standard_normal((1000, 20_000)) / 141.4; yb = Xb[:, :20].sum(1) + 0.5 * rng.standard_normal(1000)
beta_dual = Xb.T @ np.linalg.solve(Xb @ Xb.T + 0.1 * np.eye(1000), yb)   # 只解 1000 × 1000
print("d = 20000 时对偶形式的梯度范数：", np.linalg.norm(Xb.T @ (yb - Xb @ beta_dual) - 0.1 * beta_dual).round(10))
