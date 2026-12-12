"""考场上的手算：两个骰子的乘积走 100 格。"""
from fractions import Fraction as F

m1 = F(7, 2) ** 2                       # E[ab] = E[a] E[b] = 3.5²（独立）
m2 = F(91, 6) ** 2                      # E[(ab)²] = E[a²] E[b²]
over = (m2 - m1) / (2 * m1)             # 越过终点的平均格数（更新过程的近似）
print("每回合平均走", m1, "=", float(m1), "格；E[步长²] ≈", round(float(m2), 1))
print("越过终点平均", round(float(over), 2), "格；从 0 出发约", round(float((100 + over) / m1), 3), "回合")
for a in range(1, 7):
    spread = 5 * a / float(m1)          # 另一个骰子从 1 到 6：多走 5a 格，约 5a/12.25 回合
    print(f"看到 {a}：这一步平均多走 {3.5 * a - 12.25:+.2f} 格，剩余回合约 {-(3.5 * a - 12.25) / 12.25:+.2f}；"
          f"机器人估值的范围约 {spread:.2f} 回合，{'能' if spread <= 2 else '不能'}被 2 wide 全部盖住")
for S in (1, 5, 10, 20):
    print("最大数量", S, "对你有利时平均成交", round(10 * (1 - 0.9 ** S), 2), "份")
