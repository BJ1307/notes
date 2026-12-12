# 考场上让面试官在 Python 里跑的版本（Excel 的做法见讲义第 2.4 节）：列出所有结果，按整数仓位穷举，取 E[ln W] 最大的
import itertools
import numpy as np

W0 = 100
price = np.array([0.48, 2.25, 3.75, 19])                       # 硬币、d4、d6、无风险
states = [(c, a, b) for c in (0, 1) for a in range(1, 5) for b in range(1, 7)]   # 48 种，等概率
pay = np.array([[c, a, b, 20] for c, a, b in states], float)

best = (-1e9, None)
for n in itertools.product(range(-5, 6), range(0, 21), range(-25, 1), range(0, 11)):
    n = np.array(n)
    cash = W0 - price @ n                                       # 卖出收到的钱也算现金
    W = cash + pay @ n                                          # 每种结果下的财富
    if cash >= 0 and W.min() > 0:
        v = np.log(W).mean()                                    # 等概率，所以直接取平均
        if v > best[0]:
            best = (v, n)
print(best[1], np.exp(best[0]))                                 # [0 12 -16 7]，确定性等价 ≈ 109.66
