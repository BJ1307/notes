"""考场版：合约 = E[(V − 50)⁺]；天真转卖 = 好的留下、差的按 9.5 卖；理性买家看穿，市场崩掉。"""
from fractions import Fraction as F
V, P = (200, 90, 50, 5), (F(1, 10), F(2, 10), F(4, 10), F(3, 10))
opt = sum(p * max(v - 50, 0) for v, p in zip(V, P))
blind = sum(p * v for v, p in zip(V, P)) - 50
naive = sum(p * max(v - 50, blind) for v, p in zip(V, P))
bad = sum(p * v for v, p in zip(V, P) if v <= 50) / sum(p for v, p in zip(V, P) if v <= 50)
print("合约", opt, "不看直接买", blind, "看一眼多值", opt - blind)
print("天真买家", naive, "=", float(naive), "；理性买家：E[V | 你卖] =", bad, "< 50，合约还是", opt)
