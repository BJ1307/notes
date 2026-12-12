"""考场版：触发（买一张行动牌）以后我赢的概率。5 次抛硬币我得 h 分，对手得 5 − h 分；
对手先买：他 ≥ 30 买立即获胜牌；他 ≥ 10 且我 < 10，他买克制我的牌，我没钱回应。"""
from math import comb
def win_if_trigger(a, b):
    p = 0
    for h in range(6):
        t, n = a - 10 + h, b + 5 - h
        if not (n >= 30 or (n >= 10 and t < 10)):
            p += comb(5, h) / 32
    return p
for a, b in [(10, 4), (10, 5), (10, 6), (10, 7), (17, 17), (20, 24), (20, 25)]:
    print((a, b), round(win_if_trigger(a, b), 4))
