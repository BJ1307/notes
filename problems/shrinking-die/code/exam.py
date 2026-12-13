"""考场版：倒推。c 是“后面还值多少”，点数 ≥ c 就拿走。"""
def play(start, K):
    c = 0.0
    for n in reversed(range(start, 0, -K)):
        c = sum(max(x, c) for x in range(1, n + 1)) / n
        print(n, round(c, 4))
    return c
play(100, 20)                     # 10.5, 21.75, 34.26, 47.62, 61.60
print(round(play(100, 5), 2))     # 第二行起是 95 面骰子之后的价值 71.45 > 70，所以 70 要重掷
