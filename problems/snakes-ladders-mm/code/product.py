"""第 120 题第二页：两个骰子的乘积决定走几步，你只看到一个骰子，机器人看到两个。

规则（本页的读法）：
  从第 0 格出发，走到或越过第 100 格就结束。每一回合掷两个公平六面骰，走两者乘积那么多格。
  每一回合掷完、移动之前，你看到其中一个骰子 a，对“还要几回合才结束（包括这一回合）”报一个 2 wide 的 market，
  同时给出最大数量 S。机器人看到两个骰子，知道移动后的格子，它的估值是 1 + V(移动后的格子)。
  机器人的估值落在你的买卖价之间：对它不利，它也必须至少成交 1 份；第 k 份（k ≥ 2）成交的概率是 0.9^(k−1)。
  机器人的估值在你的报价外面：对它有利，它成交满 S 份。
记号：V(x) = 从第 x 格出发、还要的回合数的期望（x ≥ 100 时为 0）。
"""
from functools import lru_cache

import numpy as np

GOAL = 100
FACES = range(1, 7)
DECAY = 0.9


def fair_values(goal=GOAL):
    """V[x]，x = 0..goal−1（另外 V[x ≥ goal] = 0）。从后往前：V(x) = 1 + Σ_{a,b} V(x + ab) / 36。"""
    V = np.zeros(goal + 37)
    for x in range(goal - 1, -1, -1):
        V[x] = 1 + sum(V[x + a * b] for a in FACES for b in FACES) / 36
    return V


V = fair_values()


def bot_value(x, a, b):
    """机器人的估值：这一回合算 1，再加上移动后的期望。"""
    return 1 + V[x + a * b]


def cond_value(x, a):
    """你看到骰子 a 时的公平价：对另一个骰子平均。"""
    return np.mean([bot_value(x, a, b) for b in FACES])


def expected_units(S, decay=DECAY):
    """对你有利时机器人平均成交的份数：1 + 0.9 + 0.9² + …（共 S 项）。"""
    return (1 - decay ** S) / (1 - decay)


def market_ev(x, a, centre, S, half=1.0, decay=DECAY):
    """报 centre ± half、最大数量 S 时，你这一回合的期望盈亏（用机器人的估值当真实期望）。
    机器人估值 v 在报价里面：它挑亏得少的一边，你每份赚 min(ask − v, v − bid)，平均 expected_units(S) 份；
    v 在外面：你每份亏 |v − 最近的报价|，成交 S 份。"""
    bid, ask = centre - half, centre + half
    tot = 0.0
    for b in FACES:
        v = bot_value(x, a, b)
        if bid <= v <= ask:
            tot += min(ask - v, v - bid) * expected_units(S, decay)
        else:
            tot -= (v - ask if v > ask else bid - v) * S
    return tot / 6


def best_market(x, a, smax=30, step=0.05, half=1.0, decay=DECAY):
    """在中心的网格和 S = 1..smax 上找期望最大的报价。返回 (centre, S, ev)。"""
    vals = [bot_value(x, a, b) for b in FACES]
    grid = np.arange(min(vals) - 1.5, max(vals) + 1.5 + 1e-9, step)
    best = (None, None, -np.inf)
    for c in grid:
        for S in range(1, smax + 1):
            ev = market_ev(x, a, c, S, half, decay)
            if ev > best[2] + 1e-12:
                best = (float(c), S, float(ev))
    return best


@lru_cache(maxsize=None)
def best_market_cached(x, a):
    return best_market(x, a)


def policy_naive(x, a, S=5):
    """只看位置、不看自己的骰子：中心放 V(x)，固定 5 份。"""
    return float(V[x]), S


def policy_cond(x, a, S=5):
    """看自己的骰子：中心放 E[T | x, a]，固定 5 份。"""
    return float(cond_value(x, a)), S


def policy_best(x, a):
    c, S, _ = best_market_cached(x, a)
    return c, S


def simulate(policy, games=20000, seed=7, decay=DECAY):
    """按某个报价规则玩很多局。每一回合记录：格子、你看到的骰子、机器人看到的另一个、报价、成交份数（正 = 你买）、
    成交价、这一笔的期望盈亏（按机器人的估值）。一局结束后按真实回合数结算。返回 (每局盈亏数组, 每笔交易列表)。"""
    rng = np.random.default_rng(seed)
    pnl = np.zeros(games)
    trades = []
    for g in range(games):
        x, t, book = 0, 0, []
        while x < GOAL:
            a, b = rng.integers(1, 7, size=2)
            c, S = policy(x, a)
            bid, ask = c - 1, c + 1
            v = bot_value(x, a, b)
            if bid <= v <= ask:                                    # 对机器人不利：至少 1 份，之后按 0.9 递减
                n = 1 + sum(rng.random() < decay ** k for k in range(1, S))
                side = +1 if (v - bid) < (ask - v) else -1         # 离买价近就卖给你（你买），否则从你这买
            else:
                n = S
                side = -1 if v > ask else +1                       # 估值高于卖价：它买（你卖）
            px = bid if side > 0 else ask
            book.append([x, a, b, c, S, side * n, px, side * n * (v - px), t])
            x += a * b
            t += 1
        for row in book:                                           # 结算：真实的剩余回合数 = 总回合数 − 当时已走的回合数
            realised = t - row[8]
            pnl[g] += row[5] * (realised - row[6])
            trades.append(row[:8] + [row[5] * (realised - row[6])])
    return pnl, trades


def visit_probs(goal=GOAL):
    """每个格子在一局里被停留到的概率（从第 0 格出发）。"""
    p = np.zeros(goal + 37)
    p[0] = 1.0
    for x in range(goal):
        for a in FACES:
            for b in FACES:
                p[x + a * b] += p[x] / 36
    return p[:goal]


def trade_table(policy, decay=DECAY):
    """按某个报价规则，列出每个 (格子, 你的骰子, 另一个骰子) 的期望盈亏、机器人是否在报价外面、
    以及这种情形在一局里出现的概率。返回列表 [(x, a, b, centre, S, v, 期望盈亏, 出现概率)]。"""
    vp = visit_probs()
    rows = []
    for x in range(GOAL):
        for a in FACES:
            c, S = policy(x, a)
            for b in FACES:
                v = bot_value(x, a, b)
                if c - 1 <= v <= c + 1:
                    e = min(c + 1 - v, v - c + 1) * expected_units(S, decay)
                else:
                    e = -(v - c - 1 if v > c + 1 else c - 1 - v) * S
                rows.append((x, a, b, c, S, v, e, vp[x] / 36))
    return rows


def policy_best_s(smax):
    """中心和数量都按期望最优，数量最多 smax。"""
    cache = {}

    def f(x, a):
        if (x, a) not in cache:
            cache[(x, a)] = best_market(x, a, smax=smax)[:2]
        return cache[(x, a)]
    return f


def policy_centre_only(S=5):
    """中心按期望最优，但数量固定为 S。"""
    cache = {}

    def f(x, a):
        if (x, a) not in cache:
            cache[(x, a)] = (_best_centre(x, a, S), S)
        return cache[(x, a)]
    return f


def _best_centre(x, a, S, step=0.05):
    vals = [bot_value(x, a, b) for b in FACES]
    grid = np.arange(min(vals) - 1.5, max(vals) + 1.5 + 1e-9, step)
    evs = [market_ev(x, a, c, S) for c in grid]
    return float(grid[int(np.argmax(evs))])


def per_game_ev(policy):
    """一局的期望盈亏（解析）：Σ_x P(停在 x) × 这一回合的期望。"""
    vp = visit_probs()
    return float(sum(vp[x] * np.mean([market_ev(x, a, *policy(x, a)) for a in FACES]) for x in range(GOAL)))


# ---------- 拓展 ----------

def per_game_ev_decay(decay, smax=20):
    """拓展 1：第 k 份成交的概率改成 decay^(k−1) 时，中心和数量都最优的一局期望盈亏。"""
    vp = visit_probs()
    tot = 0.0
    for x in range(GOAL):
        for a in FACES:
            tot += vp[x] * best_market(x, a, smax=smax, decay=decay)[2] / 6
    return tot


def exact_finish_values(goal=GOAL):
    """拓展 2：必须正好落在第 goal 格；越过就原地不动。
    V(x) = 1 + Σ_{ab} [x + ab < goal] V(x + ab)/36 + [x + ab > goal] V(x)/36，正好落在 goal 时为 0。
    把 V(x) 移到左边：V(x)(1 − 越过的概率) = 1 + Σ_{x+ab<goal} V(x + ab)/36。"""
    V2 = np.zeros(goal + 1)
    for x in range(goal - 1, -1, -1):
        over = sum(1 for a in FACES for b in FACES if x + a * b > goal) / 36
        s = sum(V2[x + a * b] for a in FACES for b in FACES if x + a * b < goal) / 36
        V2[x] = (1 + s) / (1 - over)
    return V2


def simulate_exact_finish(games=20000, seed=11, goal=GOAL):
    rng = np.random.default_rng(seed)
    T = np.zeros(games)
    for g in range(games):
        x, t = 0, 0
        while x != goal:
            m = int(rng.integers(1, 7)) * int(rng.integers(1, 7))
            t += 1
            if x + m <= goal:
                x += m
        T[g] = t
    return T
