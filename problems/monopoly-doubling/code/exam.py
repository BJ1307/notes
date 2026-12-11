"""考场版：三个门槛的闭式解，加一个 10 行的值迭代来验算。"""
from fractions import Fraction as Fr

import numpy as np

# 第 1 问：跟注后没人能再加倍。跟注 2(2q-1)，弃牌 -1，相等时 q = 1/4
take_one = Fr(1, 4)
# 第 2 问：在对方刚好无差别的点加倍：我们 3/4。期望 = 碰到 3/4 的概率 2/3 乘 1，加 1/3 乘 -1
double_one = 1 - take_one
ev_one = Fr(2, 3) * 1 + Fr(1, 3) * (-1)
# 第 3 问：跟注的人拿到加倍权。有权一方的价值是 (0,-1) 到 (x,1) 的直线：-1 + 2p/x
# 跟注点 1-x 处：2 * (-1 + 2(1-x)/x) = -1  ->  4(1-x) = x  ->  x = 4/5
double_both = Fr(4, 5)
take_both = 1 - double_both


def solve(N=40, iters=20_000):
    """O：我们有加倍权的价值；T：对方有。胜率每步上下走一格。"""
    p = np.linspace(0, 1, N + 1)
    O = 2 * p - 1
    T = O.copy()
    avg = lambda V: np.r_[-1.0, (V[:-2] + V[2:]) / 2, 1.0]
    for _ in range(iters):
        O, T = (np.maximum(avg(O), np.minimum(1, 2 * T)),    # 我们：等，或加倍（他弃 +1 / 跟 2T）
                np.minimum(avg(T), np.maximum(-1, 2 * O)))   # 他：等，或加倍（我们弃 -1 / 跟 2O）
    take = p[np.argmax(2 * O >= -1 - 1e-9)]
    dbl = p[np.argmax(np.minimum(1, 2 * T) >= O - 1e-9)]
    return take, dbl


if __name__ == "__main__":
    print(take_one, double_one, ev_one, take_both, double_both, solve())
