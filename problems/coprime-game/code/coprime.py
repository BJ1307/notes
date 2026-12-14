"""2 到 30 的互质取数游戏（第 185 题）。两人轮流说一个 2 到 30 的数，不能和之前说过的任何数有公因数；
最后一个能说出数的人赢。纸笔结论：先手赢。先说 6（或 12、18、24），2 和 3 就都不能再用了，
而 30 以内不含 2、3 的数只有素数 5、7、11、13、17、19、23、29 和 25（= 5²，和 5 冲突），
剩下的游戏就是“一个素数一步”，正好 8 步，偶数，所以最后一步是你的。另一个赢法：先说 5（或 25），再按“保持偶数”应对。
代码只用来核对。"""
from functools import lru_cache

NUMS = list(range(2, 31))


def prime_set(n):
    s, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            s.add(d)
            n //= d
        d += 1
    if n > 1:
        s.add(n)
    return frozenset(s)


PF = {n: prime_set(n) for n in NUMS}
PRIMES = sorted(set().union(*PF.values()))           # 2, 3, 5, 7, 11, 13, 17, 19, 23, 29


def legal(used):
    """还能说的数：素因子都没被用过。"""
    return [n for n in NUMS if not (PF[n] & used)]


@lru_cache(maxsize=None)
def to_move_wins(used=frozenset()):
    return any(not to_move_wins(used | PF[n]) for n in legal(used))


def winning_first_moves():
    return [n for n in NUMS if not to_move_wins(PF[n])]


def remaining_after(n):
    """先说 n 以后还能说的数。"""
    return legal(PF[n])


def winning_replies(used):
    """在局面 used 下，所有能让对方必输的数。"""
    return [m for m in legal(used) if not to_move_wins(used | PF[m])]


# ---------- 拓展：一般的 N、反常规则 ----------

def game_n(N, misere=False):
    """2 到 N 的版本。misere=True 时最后说出数的人输。返回 (先手是否必胜, 所有必胜的第一步)。"""
    nums = list(range(2, N + 1))
    pf = {n: prime_set(n) for n in nums}

    @lru_cache(maxsize=None)
    def wins(used):
        moves = [n for n in nums if not (pf[n] & used)]
        if not moves:
            return misere                      # 说不出数：正常规则输；反常规则下对手说了最后一个，你赢
        return any(not wins(used | pf[n]) for n in moves)

    first = [n for n in nums if not wins(pf[n])]
    return wins(frozenset()), first


def primes_from5(N):
    return [p for p in range(5, N + 1) if prime_set(p) == frozenset([p])]
