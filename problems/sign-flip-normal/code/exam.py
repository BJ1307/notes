"""考场版：模拟一组数据，看 OLS 失败、Y² 对 X² 回归成功。"""
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(0, 1, 5000); Z = rng.choice([-1, 1], 5000); Y = 1.5 * X * Z + rng.normal(0, 0.5, 5000)
print("OLS 斜率", np.polyfit(X, Y, 1)[0])                       # 约 0
slope, inter = np.polyfit(X ** 2, Y ** 2, 1)
print("|β| 估计", np.sqrt(slope), "σe² 估计", inter)               # 约 1.5 和 0.25
