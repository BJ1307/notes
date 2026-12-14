"""用模拟数据运行考场代码 cvsel_exam.py：50 个特征里只有第 0 个有用。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cvsel_exam import nested, pick  # noqa: E402

for rho in (0.0, 0.2):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 50))
    y = rho * X[:, 0] + np.sqrt(1 - rho ** 2) * rng.normal(size=500)
    j, m, se, npos, pval = pick(X, y)
    print(f"真实相关 {rho}：选中特征 {j}，平均 CV R2 {m:+.4f}（标准误 {se:.4f}），"
          f"5 折里 {npos} 折为正，置换检验 p = {pval:.3f}，嵌套 CV 估计 {nested(X, y):+.4f}")
