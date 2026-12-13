"""考场版：6! = 720 种顺序等可能。"""
from fractions import Fraction as F
N = 720
for name, wins in (("单调", 2), ("加上交换一对", 2 + 15)):
    print(name, wins, "净期望", F(150 * wins - (N - wins), N), "公平奖金", F(N - wins, wins))
