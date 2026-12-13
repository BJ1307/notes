"""考场上的写法：成对抵消的收集。"""
from fractions import Fraction as F

# n = 3：从 k 种到 k+1 种的期望 h_k = (n + k h_{k-1}) / (n - k)
n, h, T = 3, F(0), F(0)
for k in range(n):
    h = F(n + k * h, n - k)
    T += h
    print(f"h_{k} = {h}")
print("集齐 3 种的期望：", T)                      # 1 + 2 + 7 = 10
# 回到空：a1 = 1/3 + (2/3) a2，a2 = (2/3) a1  ⇒  a1 = 3/5
print("先回到空的概率：", F(1, 3) / (1 - F(2, 3) * F(2, 3)))
# 抽 4 次后的期望种数：E[X_{t+1}] = E[X_t]/3 + 1
e = F(0)
for _ in range(4):
    e = e / 3 + 1
print("4 次后的期望种数：", e)                      # 40/27
# 大 n：只用两个变量
def T_n(n):
    h = tot = 0.0
    for k in range(n):
        h = (n + k * h) / (n - k)
        tot += h
    return tot
print([round(T_n(m) / 2 ** m, 3) for m in (10, 20, 40)])
