"""掷骰子：1 成功结束这一串，2、4、6 接在后面继续，3、5 作废重来。只用来核对页面里的手算。"""
from fractions import Fraction as F
import random


def length_dist(kmax=60):
    """成功的那一串里偶数的个数 K：P(K = k | 成功) = (1/2)^{k+1}。"""
    joint = [F(1, 2) ** k * F(1, 6) for k in range(kmax)]
    ps = F(1, 3)
    return [j / ps for j in joint], ps


def expected_length(include_one=True):
    return 2 if include_one else 1


def wrong_answer():
    """常见的错法：以为成功时每一掷都是在 {1, 2, 4, 6} 里均匀，偶数个数平均 3。"""
    return 3


def simulate(trials=200000, seed=0):
    rng = random.Random(seed)
    tot = rolls = 0
    for _ in range(trials):
        while True:
            seq = []
            ok = False
            while True:
                r = rng.randint(1, 6); rolls += 1
                if r == 1:
                    ok = True; break
                if r in (3, 5):
                    break
                seq.append(r)
            if ok:
                tot += len(seq) + 1
                break
    return tot / trials, rolls / trials
