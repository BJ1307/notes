"""考场版：四个问题都是“找最前面的换队者正好不想换的那个阈值”。"""
from fractions import Fraction as F
n = 100
s = next(s for s in range(n) if F(n - s + 1, 2) < s + 1)               # 主问题：(k+1)/2 < 自己的位置
print("主问题：前", s, "人不动，", n - s, "人换")
k = n - s
m = next(m for m in range(k + 1) if not (s + F(m + 2, 2) < k - m))      # 追问 1：再多一个人换回就不划算
print("追问 1：第二队最后", m, "人换回")
t = next(s for s in range(n) if 1 + F(n - s - 1, 4) < s + 1)            # 追问 2：成功后 1 + (A−1)/4 < 原位
print("追问 2：前", t, "人不试，", n - t, "人试")
u = next(s for s in range(n) if F(2550 - s * (s + 1) // 2, n - s) < s + 1)  # 追问 3：总和 2550 固定
print("追问 3：前", u, "人不动，", n - u, "人换")
