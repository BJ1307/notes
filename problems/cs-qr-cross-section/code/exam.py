"""考场版：相关矩阵的特征值数因子个数；目标去掉公共因子后 IC 变大；厚尾时截尾或 Huber 更有效。"""
import sys
import numpy as np
sys.path.insert(0, "code")
from cs_xsection import market, eigen_spectrum

M = market()                                            # 考场上是真实的收益矩阵（天 × 股票）
ev, mp = eigen_spectrum(M["R"])
print(f"最大特征值 {ev[0]:.0f}（占总方差 {ev[0] / len(ev):.0%}），超过噪声上界 {mp:.2f} 的有 {(ev > mp).sum()} 个")

R, S = M["R"], M["S"]
Z = R[:500] - R[:500].mean(0); V = np.linalg.svd(Z, full_matrices=False)[2][:11].T
res = R - R @ V @ V.T                                   # 去掉训练段估出的 11 个主成分
def ic(s, r):                                           # 每天的横截面相关，再平均
    s = s - s.mean(1, keepdims=True); r = r - r.mean(1, keepdims=True)
    return ((s * r).sum(1) / np.sqrt((s ** 2).sum(1) * (r ** 2).sum(1))).mean()
print(f"测试段 IC：原始收益 {ic(S[499:-1], R[500:]):.4f}，去掉因子后 {ic(S[499:-1], res[500:]):.4f}")

rng = np.random.default_rng(0); est = {"OLS": [], "截尾": []}
for _ in range(2000):
    x = rng.standard_normal(500); y = 0.05 * x + rng.standard_t(3, 500)
    est["OLS"].append(x @ y / (x @ x))
    m = np.median(y); d = np.median(abs(y - m)) / 0.6745; yw = np.clip(y, m - 3 * d, m + 3 * d)
    est["截尾"].append(x @ (yw - yw.mean()) / (x @ x))
print({k: round(np.mean(v) / np.std(v), 3) for k, v in est.items()}, "（平均/标准差，越大越好）")
