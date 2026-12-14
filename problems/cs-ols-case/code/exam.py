"""考场版：读数据 → one-hot → 加截距 → 最小二乘 → 样本外 R²。只用 numpy 和 pandas。"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "code")
from cs_olscase import make_data

df = make_data()                                        # 考场上是 pd.read_csv("data.csv")
X = pd.get_dummies(df[["x1", "x2", "x3", "x4", "x5"]], drop_first=True, dtype=float)
X["x1^2"] = df.x1 ** 2
X.insert(0, "const", 1.0)
y = df.y.to_numpy()
tr = np.random.default_rng(0).random(len(y)) < 0.7     # 七三分训练集、测试集
beta, *_ = np.linalg.lstsq(X[tr].to_numpy(), y[tr], rcond=None)
pred = X[~tr].to_numpy() @ beta
print(pd.Series(beta, index=X.columns).round(3).to_string())
print("测试集 R² =", round(1 - ((y[~tr] - pred) ** 2).sum() / ((y[~tr] - y[~tr].mean()) ** 2).sum(), 4))
