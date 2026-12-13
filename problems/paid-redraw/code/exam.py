"""考场版：一次换：x < 均值 − 费用；无限次：(hi − c)²/(2(hi − lo)) = 费用。"""
from math import sqrt
for name, lo, hi, cost in (("宝箱", 0, 20, 5), ("工作", 60000, 160000, 8000)):
    c = hi - sqrt(2 * cost * (hi - lo))
    print(name, "换一次的门槛", (lo + hi) / 2 - cost, "无限次门槛", round(c, 2), "价值", round(c + cost, 2))
# 老虎机 1..12、重转 3：E[(X − c)⁺] = (12 − c)(13 − c)/24 = 3 ⇒ c = 4
print("老虎机", [(c, (12 - c) * (13 - c) / 24) for c in (3, 4, 5)])
