# 考场版：枚举 (a, b, c)，算 X = abc/10 的均值、标准差、中位数；再算看到一部分结果后的条件期望
from math import comb

def dist(r, a0=0, b0=0, c0=0):
    out = {}
    for a in range(r + 1):
        for b in range(r + 1 - a):
            c = r - a - b
            p = comb(r, a) * comb(r - a, b) / 3 ** r
            v = (a0 + a) * (b0 + b) * (c0 + c) / 10
            out[v] = out.get(v, 0) + p
    return dict(sorted(out.items()))

d = dist(21)
m = sum(v * p for v, p in d.items())
sd = (sum(v * v * p for v, p in d.items()) - m * m) ** 0.5
acc = 0
for v, p in d.items():
    acc += p
    if acc >= 0.5:
        break
print(f"均值 {m:.3f}  标准差 {sd:.3f}  中位数 {v}  最可能 {max(d, key=d.get)}")
print("看到 8 红 4 蓝 2 绿以后：", round(sum(v * p for v, p in dist(7, 8, 4, 2).items()), 3))
