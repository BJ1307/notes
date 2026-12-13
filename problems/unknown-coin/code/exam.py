"""考场版：p 均匀时，第 t 次的期望收益是 k/(2k+1)，k = ⌈t/2⌉（t = 0 时是 0）。加起来。"""
from fractions import Fraction as F
tot = sum(F((t + 1) // 2, 2 * ((t + 1) // 2) + 1) for t in range(1, 100))
print("p 均匀：", float(tot))                                   # ≈ 47.56
for eps in (0.05, 0.08, 0.1, 0.2):
    print(f"p = 0.5 + {eps}：约 {200 * eps - 1 / (2 * eps):.1f}")    # 2εn − 1/(2ε)
