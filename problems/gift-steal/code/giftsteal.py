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


# ---------- 拓展 ----------

def general_options(v, sample, mu):
    """拓展 1：礼物价值服从任意分布（用一大批样本 sample 代表 W 的分布，均值 mu）。
    返回 (抢的期望, 自己拿的期望)。玩家 3 的规则仍是“最大的那份超过 mu 就抢”。"""
    import numpy as np
    W = np.asarray(sample)
    if v <= mu:
        steal = v
        draw = np.mean(np.minimum(W, mu))                       # W 超过 mu 就被抢，换成均值 mu
    else:
        steal = np.mean(np.where(W < v, mu, v))                 # W < v 时你的 v 是最大的，被抢
        draw = np.mean(np.where(W > v, mu, W))                  # W > v 时 W 是最大的，被抢
    return float(steal), float(draw)


def four_players(n=300):
    """拓展 2：四个人、四份礼物（独立 U[0, 100]），规则同原题，玩家 4 最后。
    在 n 个格点上数值积分做倒推。返回 (格点 v, 玩家 2 抢的期望, 玩家 2 自己拿的期望, 四人的期望)。"""
    import numpy as np
    g = (np.arange(n) + 0.5) * 100 / n                         # 均匀分布的格点（中点法）

    def last(mine, o1, o2):
        """玩家 4 行动后，手里是 mine 的人的期望：mine 是三份里最大且 > 50 就被抢，换成 50。"""
        top = (mine > 50) & (mine >= o1) & (mine >= o2)
        ties = 1 + (mine == o1) + (mine == o2)                  # 格点上并列时，平分“被抢”的概率
        w = top / ties
        return w * 50.0 + (1 - w) * mine

    # 玩家 3 面对 (p1, p2)：三个选项，对补拿的 W2 积分；P[i, j, k] = 局面 p1 = g[i]、p2 = g[j]、W2 = g[k]
    P1 = g[:, None, None]; P2 = g[None, :, None]; W2 = g[None, None, :]
    opt3 = np.stack([
        last(W2, P1, P2).mean(axis=2),                          # 0：自己拿 W2
        last(P1, W2, P2).mean(axis=2),                          # 1：抢玩家 1 的 p1，玩家 1 补拿 W2
        last(P2, P1, W2).mean(axis=2),                          # 2：抢玩家 2 的 p2，玩家 2 补拿 W2
    ])
    choice = opt3.argmax(axis=0)                                # 玩家 3 的最优选项
    # 玩家 2 在每个选项下最终的期望（对 W2 积分）
    pay2 = np.stack([
        last(P2, P1, W2).mean(axis=2),                          # 玩家 3 自己拿：玩家 2 仍持 p2
        last(P2, W2, P1).mean(axis=2),                          # 玩家 3 抢 p1：玩家 1 补拿 W2
        last(W2, P1, P2).mean(axis=2),                          # 玩家 3 抢 p2：玩家 2 补拿 W2
    ])
    pay1 = np.stack([
        last(P1, P2, W2).mean(axis=2),
        last(W2, P1, P2).mean(axis=2),
        last(P1, P2, W2).mean(axis=2),
    ])
    v2 = np.take_along_axis(pay2, choice[None], 0)[0]           # v2[i, j]：局面 (p1, p2) 下玩家 2 的期望
    v1 = np.take_along_axis(pay1, choice[None], 0)[0]
    v3 = opt3.max(axis=0)
    # 抢：玩家 2 持 v，玩家 1 补拿 W1：局面 (p1, p2) = (W1, v)，对 W1 平均
    steal = v2.mean(axis=0)                                     # steal[j]：玩家 2 持 g[j]、玩家 1 是随机的 W1
    # 自己拿：局面 (p1, p2) = (v, W1)，对 W1 平均
    draw = v2.mean(axis=1)                                      # draw[i]：玩家 1 持 g[i]、玩家 2 是随机的 W1
    best_steal = steal > draw
    # 四人的期望（玩家 2 用最优选择）
    tot = np.zeros(4)
    for i in range(n):
        if best_steal[i]:
            tot[0] += v1[:, i].mean(); tot[1] += v2[:, i].mean(); tot[2] += v3[:, i].mean()
        else:
            tot[0] += v1[i, :].mean(); tot[1] += v2[i, :].mean(); tot[2] += v3[i, :].mean()
    tot[:3] /= n
    tot[3] = 200 - tot[:3].sum()                                # 四份礼物的总期望是 200（玩家 4 用差额）
    return g, steal, draw, tot


def four_threshold(n=300):
    """拓展 2：玩家 2 开始抢的门槛（抢和自己拿的期望相交的位置，线性插值）。"""
    import numpy as np
    g, s, d, _ = four_players(n)
    diff = s - d
    k = int(np.argmax(diff > 0))
    return float(g[k - 1] + (g[k] - g[k - 1]) * (-diff[k - 1]) / (diff[k] - diff[k - 1]))


def p4_value():
    """拓展 2：玩家 4 的期望和前面怎么选无关：三份已拆的礼物是四份里随机的三份。
    最大的那份密度 3h²/10⁶；超过 50 就抢，否则拿最后一份：∫_50^100 3h³/10⁶ dh + 50/8 = 1125/16 + 25/4 = 1225/16。"""
    return F(1125, 16) + F(25, 4)
