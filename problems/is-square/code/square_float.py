"""第 12 题：实数坐标，相对容差版

来源：面试题练习 notebook 第 48 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
def is_square(points, tol=1e-9):
    def close(a, b):
        return abs(a - b) <= tol * max(abs(a), abs(b))

    d = []
    for i in range(4):
        for j in range(i + 1, 4):
            dx = points[i][0] - points[j][0]
            dy = points[i][1] - points[j][1]
            d.append(dx * dx + dy * dy)
    d.sort()
    s = d[0]
    return (s > 0
            and all(close(x, s) for x in d[:4])
            and all(close(x, 2 * s) for x in d[4:]))
