"""第 12 题：已知全是整数，最简精确版

来源：面试题练习 notebook 第 53 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
def is_square(points):
    d = []
    for i in range(4):
        for j in range(i + 1, 4):
            dx = points[i][0] - points[j][0]
            dy = points[i][1] - points[j][1]
            d.append(dx * dx + dy * dy)
    d.sort()
    return d[0] > 0 and d[0] == d[1] == d[2] == d[3] and d[4] == d[5] == 2 * d[0]
