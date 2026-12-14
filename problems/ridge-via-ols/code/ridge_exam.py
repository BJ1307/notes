import numpy as np


def ridge_via_ols(X, y, lam):
    Xc, yc = X - X.mean(0), y - y.mean()                  # 中心化：截距不受惩罚
    p = X.shape[1]
    Xa = np.vstack([Xc, np.sqrt(lam) * np.eye(p)])        # 在 X 下面拼 p 行假观测
    ya = np.concatenate([yc, np.zeros(p)])                # 假观测的 y 都是 0
    b = np.linalg.lstsq(Xa, ya, rcond=None)[0]            # 任何 OLS 求解器
    return y.mean() - X.mean(0) @ b, b                    # 截距、系数


if __name__ == "__main__":
    X = np.array([[1.0], [2.0]]); y = np.array([1.0, 3.0])
    print(ridge_via_ols(X, y, 1.0))
