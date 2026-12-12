"""考场版：你要 B 轮，就得扛住对手 B 次进攻：B·m′ < 你的奶酪 N − m。枚举 m。"""
from math import ceil
for N in (6, 100):
    best = max(range(1, N), key=lambda m: sum(ceil((N - mp) / m) * mp < N - m for mp in range(1, N)))
    wins = [mp for mp in range(1, N) if ceil((N - mp) / best) * mp < N - best]
    print(N, best, len(wins), "/", N - 1)
