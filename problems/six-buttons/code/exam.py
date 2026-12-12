"""考场版：第一轮按 3 个，列出 20 种情况，看两轮总收益的平均。"""
from itertools import combinations
total = 0
for good in combinations(range(6), 3):                  # 哪 3 个按钮是 +1
    v = [1 if i in good else -1 for i in range(6)]
    r1 = v[0] + v[1] + v[2]                             # 第一轮按 0、1、2 号
    r2 = r1 if r1 > 0 else v[3] + v[4] + v[5]           # 赚了就再按同样 3 个，否则按另外 3 个
    total += r1 + r2
print(total / 20)                                       # 1.2
