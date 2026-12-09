"""第 12 题：整数或有限位小数，Fraction(str(x)) 精确版

来源：面试题练习 notebook 第 51 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
from fractions import Fraction


def is_square(points):
    p = [(Fraction(str(x)), Fraction(str(y))) for x, y in points]
    d = []
    for i in range(4):
        for j in range(i + 1, 4):
            dx = p[i][0] - p[j][0]
            dy = p[i][1] - p[j][1]
            d.append(dx * dx + dy * dy)
    d.sort()
    return d[0] > 0 and d[0] == d[1] == d[2] == d[3] and d[4] == d[5] == 2 * d[0]
