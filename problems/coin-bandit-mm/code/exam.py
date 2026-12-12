"""考场上的手算：硬币选择游戏。"""
from fractions import Fraction as F
from math import erf, exp, pi, sqrt

Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)

sigma = 0.15
a = (1 / (4 * sigma ** 2) - 1) / 2                         # Beta(a, a) 的方差 = σ²：先验相当于看过 a 正 a 反
print("先验相当于看过", round(a, 1), "次正面、", round(a, 1), "次反面")
print("4 次 3 正：后验均值", round((a + 3) / (2 * a + 4), 3), "（不是 0.75）")
print("公平硬币 4 次至少 3 正：", F(4 + 1, 16), "=", 5 / 16)
print("40 次 30 正：", round((a + 30) / (2 * a + 40), 3), "；40 次 28 正：", round((a + 28) / (2 * a + 40), 3), "；3 次 2 正：", round((a + 2) / (2 * a + 3), 3))
emax9 = 1.485                                               # 9 个标准正态的最大值的期望
print("9 枚里最好的一枚平均", round(0.5 + emax9 * sigma, 3), "；事先知道是哪枚：约", round(100 * (0.5 + emax9 * sigma)), "次正面")
print("手算的策略：前 20 次找硬币（平均 0.5），后 80 次用找到的 0.68 左右：", 20 * 0.5 + 80 * 0.68)
for sd, lab in ((0.133, "3 次 2 正"), (0.066, "40 次 28 正"), (0.15, "没试过")):
    h = 0.06
    z = h / sd
    loss = 2 * (sd * phi(z) - h * (1 - Phi(z)))            # E[(|p − c| − h)⁺]，正态近似
    print(f"{lab}：后验标准差 {sd}，12 个点、对方看过真实值时平均亏 {loss:.3f}；6 个点、对方没看时平均赚 0.030")
