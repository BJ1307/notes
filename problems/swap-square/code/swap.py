"""第 13 题 交换一对数字后恢复 a² = b：两层循环版

来源：面试题练习 notebook 第 56 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
def one_swap_apart(s, t):
    if len(s) != len(t):
        return False
    diff = [i for i in range(len(s)) if s[i] != t[i]]
    return len(diff) == 2 and s[diff[0]] == t[diff[1]] and s[diff[1]] == t[diff[0]]


def recover(x, y):
    xs, ys = str(x), str(y)
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[i] == xs[j]:
                continue
            d = list(xs)
            d[i], d[j] = d[j], d[i]
            if d[0] == '0':
                continue
            a = int(''.join(d))
            if one_swap_apart(str(a * a), ys):
                return a, a * a
    return -1
