import numpy as np

x = np.arange(1, 10)                       # d9 的九个结果，每个概率 1/9
def ev(f): return f.mean()
def hedge(target, tool): return np.cov(target, tool, bias=True)[0, 1] / tool.var()

print(ev(x), x.var(), ev(x**2), (x**2).var())          # 5, 20/3, 31.67, 700.9
print(hedge(x**2, x))                                    # 10
r = (x - 5) ** 2                                         # 用 X 对冲以后剩下的部分
d = abs(x - 5)
print(ev(d), hedge(r, d), r.var() - hedge(r, d) ** 2 * d.var())   # 2.22, 4.29, 2.48

def reroll_value(pnl, cost=10):                          # V = E[max(pnl, V - cost)]
    v = pnl.mean()
    for _ in range(100):
        v = np.maximum(pnl, v - cost).mean()
    return v, x[pnl >= v - cost]

print(reroll_value(36 - x**2))                           # 空 1 份 X²（卖在 36）：17，保留 1..5
