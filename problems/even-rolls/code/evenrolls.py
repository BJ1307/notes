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


def conditional_mean(a, b, kmax=400):
    """一般情形：每掷以概率 a 成功、b 作废、c = 1 − a − b 继续。成功的那一串里“继续”的个数的条件平均
    （直接按 P(k, 成功)/P(成功) 求和，不假设独立）。应等于 c/(1 − c)，和 a、b 怎么分无关。"""
    a, b = F(a), F(b)
    c = 1 - a - b
    joint = [c ** k * a for k in range(kmax)]
    ps = sum(joint)
    return float(sum(k * j for k, j in enumerate(joint)) / ps), float(c / (1 - c))


def mossel(kmax=400):
    """掷到第一个 6 为止，已知之前全是偶数：平均掷几次（含最后的 6）。精确求和。"""
    joint = [F(1, 3) ** (t - 1) * F(1, 6) for t in range(1, kmax)]   # 前 t − 1 掷是 2 或 4，第 t 掷是 6
    ps = sum(joint)
    return float(sum(t * j for t, j in zip(range(1, kmax), joint)) / ps)


def backward_tail(k):
    """从成功的 1 往回看：前面至少有 k 个连续偶数的概率 = ((5/6)(3/5))^k = (1/2)^k。"""
    return (F(5, 6) * F(3, 5)) ** k
