"""考场版：第 1 问的公式和角度版；第 2 问用模拟数据核对 a·b = r²。"""
import numpy as np

def corr_range(a, b):
    s = np.sqrt((1 - a**2) * (1 - b**2))
    return a * b - s, a * b + s

for a, b in [(0.9, 0.9), (0.5, 0.5), (0.8, 0.6)]:
    lo, hi = corr_range(a, b)
    t1, t2 = np.arccos(a), np.arccos(b)                     # 角度版：夹角在 |θ1 − θ2| 和 θ1 + θ2 之间
    print(f"a={a}, b={b}: [{lo:.3f}, {hi:.3f}]  角度版 [{np.cos(min(t1 + t2, np.pi)):.3f}, {np.cos(abs(t1 - t2)):.3f}]")

rng = np.random.default_rng(0)
x = rng.standard_normal(10_000); y = 0.5 * x + 0.8 * rng.standard_normal(10_000)
C = np.cov(x, y)
a, b = C[0, 1] / C[0, 0], C[0, 1] / C[1, 1]                  # y 对 x、x 对 y 的斜率
print(f"a = {a:.4f}, b = {b:.4f}, a·b = {a * b:.4f}, r² = {np.corrcoef(x, y)[0, 1] ** 2:.4f}")
