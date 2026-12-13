"""考场版：先说 6，看看还剩哪些数。"""
from math import gcd
left = [n for n in range(2, 31) if gcd(n, 6) == 1]
print("说 6 以后还能说：", left)               # 5 7 11 13 17 19 23 25 29，其中 5 和 25 互相冲突
print("等于 8 个素数各一步 → 偶数步 → 最后一步是我的")
print("说 30 以后还能说：", [n for n in range(2, 31) if gcd(n, 30) == 1], "→ 7 步，奇数，对手赢")
