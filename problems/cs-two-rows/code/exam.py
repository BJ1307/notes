"""考场版：列出全部发牌，pandas 按 (a1, b1) 分组得到面试官的估值，再算各宽度下的期望盈亏。"""
import itertools
import numpy as np
import pandas as pd

D = pd.DataFrame(list(itertools.permutations(range(1, 14), 6)), columns=["a1", "a2", "a3", "b1", "b2", "b3"])
sA, sB = D[["a1", "a2", "a3"]].sum(axis=1), D[["b1", "b2", "b3"]].sum(axis=1)
X = {"和": sA + sB, "最大": np.maximum(sA, sB), "二元": 100 * (sA > sB)}
for name, x in X.items():
    m = x.mean()                                             # 你的估值
    th = x.groupby([D.a1, D.b1]).transform("mean")           # 面试官的估值（每一行对应他看到的 a1、b1）
    gap = (th - m).abs()
    res = "  ".join(f"w={w}: 强制 {w / 2 - gap.mean():+.2f} / 可选 {-(gap - w / 2).clip(lower=0).mean():+.2f}" for w in (2, 4, 6, 8))
    print(f"{name}  均值 {m:.2f}  E|θ−m| {gap.mean():.2f}  {res}")
