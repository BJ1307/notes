import numpy as np
rng = np.random.default_rng(0)
n, k, T = 5, 2, 200_000
v = np.array([3.0, -1.0, 2.0, 0.5, 1.0])
U, _ = np.linalg.qr(rng.standard_normal((T, n, k)))   # T 个均匀随机子空间的标准正交基
y = np.einsum("tjk,j->tk", U, v)                      # y = U^T v，每个都是 k 维
vh = np.einsum("tjk,tk->tj", U, y)                    # v_hat = U y，回到 n 维
print(vh.mean(0), k / n * v)
