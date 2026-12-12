"""考场上的账（第二页）：只用加减乘除和一张正态表。"""
from math import erf, exp, pi, sqrt

Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)

# 1. 收益 = 放了几张：3 张一定放得下，之后每一步“放得下”的概率连乘再相加
fit = [0.97, 0.90, 0.75, 0.60, 0.45, 0.30]
alive, cards = 1.0, 3.0
for f in fit:
    alive *= f
    cards += alive
print("放了几张（第一页的放得下概率）", round(cards, 2))

# 2. 谁来玩：他买他玩（约 55），他卖你玩（约 46）；中心放在中点，每个 market 的期望 = 半宽 − 差的一半
you, him = 46, 55
centre, gap = (you + him) / 2, (him - you) / 2
print("中心", centre, "每个 market 少赚", gap)
for ws in ([27, 24, 21, 18, 15, 12, 9, 6, 3, 0], [16, 14, 12, 10, 8, 6, 4, 2]):
    good = [w for w in ws if w / 2 > gap]
    print("报这些宽度", good, "合计期望", sum(w / 2 - gap for w in good))

# 3. 知道他上一笔的方向：中心误差 e ~ N(0, s²)，平均偏差 0.80s；知道符号、挪 0.8s 以后约 0.48s
s = 5
print("知道方向以后每个 market 多赚", round((0.80 - 0.48) * s, 2))

# 4. 保险（正态近似）：空头时分数 ~ N(55, 36²)，卖价 60；亏损超过 cap 的期望赔付 = σφ(z) − (k − μ)(1 − Φ(z))
mu, sd, ask = 55, 36, 60
for cap, price in ((50, 1), (35, 2), (20, 3)):
    k = ask + cap
    z = (k - mu) / sd
    pay = sd * phi(z) - (k - mu) * (1 - Phi(z))
    print(f"保险 cap {cap}：价 {price}，空头时平均赔 {pay:.2f}")
