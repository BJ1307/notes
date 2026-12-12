# 考场版（第 1 部分）：面试官给 survivors.csv，只有回来的 212 艘船；HP 起始 100，载货量 0–200 均匀
import numpy as np
import pandas as pd

df = pd.read_csv("data/survivors.csv")                  # 列：hp, cargo, pirates, asteroids, junk
print(df.describe().round(2))                           # asteroids 全是 0：撞上小行星的船都没回来

# ① 碎片：只看没遇到海盗、遇到过碎片的船，每次碎片的伤害 = 掉的血 / 次数
j = df[(df.pirates == 0) & (df.junk > 0)].assign(per=lambda d: (100 - d.hp) / d.junk)
print(j.groupby("junk").per.agg(["mean", "std", "count"]).round(1))   # 次数越多越偏低：截断
mu_j = j[j.junk == 1].per.mean()                        # 1 次的那组几乎没截断，用它

# ② 海盗：扣掉估计的碎片伤害，平均到每次海盗，再按碎片次数分组
p = df[df.pirates > 0].assign(per=lambda d: (100 - d.hp - mu_j * d.junk) / d.pirates)
print(p.groupby("junk").per.agg(["mean", "count"]).round(1))          # 约 60、40、20 多

# ③ 货量：分段看回来了几艘（发出时每段约 250 艘）、回来的船平均遇到几次海盗
g = df.groupby(pd.cut(df.cargo, [0, 50, 100, 150, 200], include_lowest=True), observed=True)
print(g.agg(back=("hp", "size"), pirates=("pirates", "mean")).assign(rate=lambda d: d.back / 250).round(3))
