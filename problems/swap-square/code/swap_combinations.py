"""第 13 题：用 itertools.combinations 的版本

来源：面试题练习 notebook 第 57 格（金标准，函数体原样保留，只去掉了末尾的测试打印）。"""
from itertools import combinations


def one_swap_apart(s, t):
    if len(s) != len(t):
        return False
    diff = [i for i in range(len(s)) if s[i] != t[i]]
    return len(diff) == 2 and s[diff[0]] == t[diff[1]] and s[diff[1]] == t[diff[0]]


def recover(x, y):
    xs, ys = str(x), str(y)
    for i, j in combinations(range(len(xs)), 2):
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
