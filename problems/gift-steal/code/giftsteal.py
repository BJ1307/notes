"""三人抢礼物（第 210 题）：三份礼物独立 U[0, 100]。玩家 1 随机拿一份；玩家 2 可以随机拿，也可以抢玩家 1 的；
玩家 3 可以随机拿，也可以抢前两人中任意一人的；被抢的人立刻从剩下的礼物里随机补拿。
纸笔结论：玩家 3 只抢手里最大的那份、而且只在它 > 50（剩下那份的期望）时抢。
你是玩家 2、看到玩家 1 的礼物值 v：抢的期望 v（v ≤ 50）或 v − v(v − 50)/100（v > 50）；自己拿的期望 37.5 + ((v − 50)⁺)²/200。
所以 v > 37.5 就抢。玩家 2 的期望 4475/96 ≈ 46.6。代码只用来核对。"""
from fractions import Fraction as F
import random


def p2_steal(v):
    """抢玩家 1 的 v；玩家 1 补拿 W ~ U[0,100]；玩家 3 抢 max(v, W)（若 > 50）。v 被抢时你补拿最后一份（期望 50）。"""
    v = F(v)
    if v <= 50:
        return v
    return v - v / 100 * (v - 50)          # 以 P(W < v) = v/100 的概率 v 是最大的、被抢，换成期望 50


def p2_draw(v):
    """自己随机拿 W；玩家 3 抢 max(v, W)（若 > 50）；W 被抢的条件是 W > max(v, 50)，那时你补拿（期望 50）。"""
    v = F(v)
    m = max(v, F(50))
    return F(50) - (F(2500) - (m - 50) ** 2) / 200


def threshold():
    return F(75, 2)


def p2_value():
    """玩家 2 的期望 = ∫ max(抢, 拿) dv/100 = (5625/4 + 4375/8 + 8125/3)/100 = 4475/96。"""
    return (F(5625, 4) + F(4375, 8) + F(8125, 3)) / 100


def simulate(trials=400000, seed=1, steal_at=37.5):
    """完整模拟三个人（玩家 2 用门槛 steal_at，玩家 3 用“抢最大的且 > 50”）。返回三人平均价值。"""
    rng = random.Random(seed)
    tot = [0.0, 0.0, 0.0]
    for _ in range(trials):
        gifts = [rng.uniform(0, 100) for _ in range(3)]
        rng.shuffle(gifts)
        pool = gifts[:]
        hold = [pool.pop(), None, None]                    # 玩家 1 随机拿
        if hold[0] > steal_at:                             # 玩家 2 抢
            hold[1] = hold[0]
            hold[0] = pool.pop(rng.randrange(len(pool)))   # 玩家 1 补拿
        else:
            hold[1] = pool.pop(rng.randrange(len(pool)))
        j = 0 if hold[0] >= hold[1] else 1                 # 玩家 3：看最大的那份
        if hold[j] > 50:
            hold[2] = hold[j]
            hold[j] = pool.pop()                           # 被抢的人补拿最后一份
        else:
            hold[2] = pool.pop()
        for i in range(3):
            tot[i] += hold[i]
    return [t / trials for t in tot]


def p3_value():
    """玩家 3 的期望和玩家 2 怎么选无关：手里的两份总是“三份里随机的两份”。
    最大的那份 H 的密度 2h/10⁴；H > 50 抢 H，否则拿最后一份（期望 50）：E = ∫_50^100 2h²/10⁴ dh + 50/4 = 425/6。"""
    return F(175, 3) + F(25, 2)
