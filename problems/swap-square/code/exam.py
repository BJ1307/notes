# 考场版：交换可以撤销——在 x 里把每一对不同的数字换回来，平方，看和 y 是否只差一次交换
def one_swap_apart(s, t):
    if len(s) != len(t):
        return False
    d = [i for i in range(len(s)) if s[i] != t[i]]
    return len(d) == 2 and s[d[0]] == t[d[1]] and s[d[1]] == t[d[0]]


def recover(x, y):
    xs, ys = str(x), str(y)
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] == xs[j]:
                continue                                  # 相同数字换了等于没换
            d = list(xs); d[i], d[j] = d[j], d[i]
            if d[0] == "0":
                continue                                  # a 不能有前导零
            a = int("".join(d))
            if one_swap_apart(str(a * a), ys):
                return a, a * a
    return -1
