# 考场版：最后一轮、活动筹码 x = 40 时，各种下注额的“等价确定筹码”（对数效用）
from math import exp, log

def final(x):                        # 最后用不用“加倍”：挑大的
    return max(x + 40, 2 * x)

def ce(x, s, p):                     # 赢的概率 p、拿出 s 个筹码
    lo = final(x - s)
    return exp(p * log(final(x + s)) + (1 - p) * log(lo)) if lo > 0 else 0.0

for name, p in (("公平", 0.5), ("信息", 0.6)):
    best = max(range(41), key=lambda s: ce(40, s, p))
    print(name, "market：", [(s, round(ce(40, s, p), 1)) for s in (0, 10, 16, 20, 30, 32, 40)], " 最好", best)

# 风险中性：每轮全押、最后 x > 40 才加倍（5 轮、赢的概率 0.6）
p, R = 0.6, 5
print("风险中性的期望：", p ** R * 2 * 40 * 2 ** R + (1 - p ** R) * 40, " 一开始就加倍：", 80 * (2 * p) ** R)
