"""考场版：X 状态的 2×2 矩阵 [[W', 1], [1, 0]]，值 v = 1/(2 − W')；从期限倒推。"""
from fractions import Fraction as F
H = 12
W = F(0)                      # 第 H − 1 天的 X：来不及了，值 0
for d in range(H - 2, 1, -1):
    W = 1 / (2 - W)           # 你盖楼的概率 = 对手拆楼的概率 = 这一天的值
print("期限", H, "天：第 2 天 X 的值", W, "= 1 − 1/(H − 2)")
eps = F(1, 100)
print("无期限，每天以 ε =", eps, "招募：至少赢", 1 - eps)
