"""三人各抽一张 1–10 的牌，你对“三张牌之和”分别给每个人报零价差的价格，每次成交 1 手。

模型（页面第 0 节的假设）：
- 牌 c₁, c₂, c₃ 独立、均匀取 1..10；和 S = c₁ + c₂ + c₃。
- 第 i 个人只知道自己的牌，他心里的价值 v_i = c_i + 11（另外两张平均各 5.5）。
- 你报价 m：v_i > m 他买（你卖），v_i < m 他卖（你买），v_i = m 他无所谓、随机选一边。
- 你的盈亏：他买 → m − S；他卖 → S − m。
- 整数情况：m 只能是整数。实数情况：m 可以取任意实数——等价于“报整数价，但自己决定平局往哪边”（报 k − ε 时 v = k 的人买，报 k + ε 时卖）。
"""
from fractions import Fraction as F
from itertools import product
import random

CARDS = range(1, 11)
EPS = F(1, 10**6)


def value(c):
    return c + 11


def quotes(real):
    """候选报价。实数：每个整数 k 的 k − ε 和 k + ε（最优价总在这些点上，第 5.1 节）；整数：11..22。"""
    if real:
        return [k + s * EPS for k in range(11, 23) for s in (-1, 1)]
    return [F(k) for k in range(11, 23)]


def response_probs(c, m):
    """(买的概率, 卖的概率)。"""
    v = value(c)
    if v > m:
        return 1, 0
    if v < m:
        return 0, 1
    return F(1, 2), F(1, 2)


def mean(post):
    tot = sum(post.values())
    return sum(c * w for c, w in post.items()) / tot


def expected_trade(m, post_i, mean_others):
    """对第 i 个人报 m 的期望盈亏：牌的后验 post_i（权重字典），另外两张牌的后验均值之和 mean_others。"""
    tot = sum(post_i.values())
    e = F(0)
    for c, w in post_i.items():
        pb, ps = response_probs(c, m)
        es = c + mean_others           # 给定 c_i 时 S 的条件期望
        e += w * (pb * (m - es) + ps * (es - m))
    return e / tot


def update(post, m, action):
    """按对方的买（'B'）或卖（'S'）更新后验权重。"""
    out = {}
    for c, w in post.items():
        pb, ps = response_probs(c, m)
        x = w * (pb if action == "B" else ps)
        if x:
            out[c] = x
    return out


def single_quote_best(real=True):
    """什么都不知道，只报一次：每个价格的期望盈亏，以及最好的价格。"""
    post = {c: F(1) for c in CARDS}
    vals = {m: expected_trade(m, post, F(11)) for m in quotes(real)}
    best = max(vals.values())
    return best, [m for m, v in vals.items() if v == best], vals


def one_shot_sequential(real=True):
    """每人只成交一次，按 1、2、3 的顺序报价，后面的报价可以用前面的人的买卖。精确动态规划。

    返回 (最优总期望, 每个人的期望贡献, 第一个人的最优报价)。
    """
    uni = {c: F(1) for c in CARDS}

    def solve(k, posts):
        # posts：已经报过的人的后验（列表）；第 k 个人还没报（k = 0, 1, 2）
        if k == 3:
            return F(0), []
        mean_known = sum(mean(p) for p in posts)
        mean_others = mean_known + F(11, 2) * (2 - len(posts))
        best = None
        for m in quotes(real):
            e_now = expected_trade(m, uni, mean_others)
            # 对方的买卖的概率，以及之后的最优值
            fut, parts = F(0), None
            for a in ("B", "S"):
                p = update(uni, m, a)
                pa = sum(p.values()) / 10
                if pa:
                    v, sub = solve(k + 1, posts + [p])
                    fut += pa * v
            tot = e_now + fut
            if best is None or tot > best[0]:
                best = (tot, m, e_now)
        return best[0], [best[1]]

    total, first = solve(0, [])
    return total, first[0]


def one_shot_policy(real=True):
    """同上，但列出每一步的最优报价：[(第几个人, 前面的人的牌的可能范围, 报价, 这一笔的期望, 之后的总期望)]。"""
    uni = {c: F(1) for c in CARDS}
    rows = []

    def solve(posts, record):
        k = len(posts)
        if k == 3:
            return F(0)
        mean_others = sum(mean(p) for p in posts) + F(11, 2) * (2 - k)
        best = None
        for m in quotes(real):
            e_now = expected_trade(m, uni, mean_others)
            fut = F(0)
            for a in ("B", "S"):
                p = update(uni, m, a)
                pa = sum(p.values()) / 10
                if pa:
                    fut += pa * solve(posts + [p], False)
            if best is None or e_now + fut > best[0]:
                best = (e_now + fut, m, e_now)
        if record:
            rng = ["{" + ",".join(str(c) for c in sorted(p)) + "}" for p in posts]
            rows.append((k + 1, rng, best[1], best[2], best[0]))
            for a in ("B", "S"):
                p = update(uni, best[1], a)
                if p:
                    solve(posts + [p], True)
        return best[0]

    solve([], True)
    return rows


def search_quote(post, real=True):
    """二分查找用的报价：把后验尽量对半分（按权重）。实数时报 t + 1/2，整数时报 t。"""
    cs = sorted(post)
    tot = sum(post.values())
    acc, t = F(0), cs[0]
    for c in cs:
        acc += post[c]
        if acc * 2 >= tot:
            t = c
            break
    if real:
        if t == cs[-1]:
            t = cs[-2]
        return F(2 * t + 23, 2)        # 11 + t + 1/2：小于等于 t 的卖、大于 t 的买
    return F(t + 11) if len(cs) > 2 else F(cs[0] + 11)


def exploit_quote(v, S, real=True):
    """知道 S 以后对价值 v 的人的最优报价和盈亏。"""
    if real:
        if S < v:
            return v - EPS, v - EPS - S          # 他买，你在略低于 v 的价卖
        return v + EPS, S - v - EPS              # 他卖，你在略高于 v 的价买（S = v 时约等于 0）
    if S <= v - 1:
        return F(v - 1), v - 1 - S
    if S >= v + 1:
        return F(v + 1), S - v - 1
    return F(v), F(0)                             # 只差 0 或 1：最多做到不亏


def play(cards, rounds, real=True, strategy="learn", rng=None):
    """玩一局：每一轮按 1、2、3 的顺序给三个人各报一次价（后面的人可以用前面的人这一轮的买卖）。

    strategy：'learn' 先二分查找、三张都确定后再赚；'greedy' 每次都报当前期望最大的价；
    'hybrid' 还没问出某人的牌时，只在能把他的牌分成两半的报价里挑期望最高的，问出来以后按期望最大报价。

    返回 (总盈亏, 每一步的记录 [(轮, 人, 报价, 买卖, 盈亏)])。
    """
    rng = rng or random.Random(0)
    S = sum(cards)
    posts = [{c: F(1) for c in CARDS} for _ in range(3)]
    log, total = [], F(0)
    for r in range(rounds):
        known = all(len(p) == 1 for p in posts)
        for i in range(3):
            c = cards[i]
            v = value(c)
            if known and strategy == "learn":
                m, _ = exploit_quote(v, S, real)
            elif strategy == "learn" and len(posts[i]) > 1:
                m = search_quote(posts[i], real)
            elif strategy == "hybrid" and len(posts[i]) > (1 if real else 2):
                # 还没问出这个人的牌：只在“能把后验分成两半”的报价里，挑期望最高的
                mo = sum(mean(posts[j]) for j in range(3) if j != i)
                splits = [m for m in quotes(real) if informative(posts[i], m)]
                m = max(splits, key=lambda m: (expected_trade(m, posts[i], mo), -abs(m - search_quote(posts[i], real))))
            else:
                mo = sum(mean(posts[j]) for j in range(3) if j != i)
                cand = quotes(real)
                vals = [(expected_trade(m, posts[i], mo), m) for m in cand]
                best = max(v_ for v_, _ in vals)
                # 同样好的价里，选信息最多的（把后验分得最开）
                def info(m):
                    pb = sum(w * response_probs(c_, m)[0] for c_, w in posts[i].items())
                    return -abs(pb / sum(posts[i].values()) - F(1, 2))
                m = max((m for v_, m in vals if v_ == best), key=info)
            pb, _ = response_probs(c, m)
            a = "B" if (pb == 1 or (pb == F(1, 2) and rng.random() < 0.5)) else "S"
            pnl = (m - S) if a == "B" else (S - m)
            total += pnl
            posts[i] = update(posts[i], m, a)
            log.append((r + 1, i + 1, m, a, pnl))
    return total, log


def informative(post, m):
    """报 m 以后，买和卖两种回答是否都可能、而且至少有一种回答能排除掉某张牌。"""
    pb = sum(w * response_probs(c, m)[0] for c, w in post.items())
    ps = sum(w * response_probs(c, m)[1] for c, w in post.items())
    if pb == 0 or ps == 0:
        return False
    return len(update(post, m, "B")) < len(post) or len(update(post, m, "S")) < len(post)


def exploit_mean(real=True):
    """知道 S 以后每人每次的平均利润：E|D|（实数）或 E[(|D| − 1)⁺]（整数），D = 另外两张牌之和 − 11。"""
    tot = F(0)
    for a, b in product(CARDS, CARDS):
        d = abs(a + b - 11)
        tot += d if real else max(d - 1, 0)
    return tot / 100


def search_depths():
    """实数二分查找：每张牌需要几次报价才能确定（按 search_quote 的规则）。"""
    out = {}
    for c in CARDS:
        post, n = {x: F(1) for x in CARDS}, 0
        while len(post) > 1:
            m = search_quote(post, True)
            a = "B" if value(c) > m else "S"
            post = update(post, m, a)
            n += 1
        out[c] = n
    return out


def simulate(rounds, real, strategy, games=2000, seed=0):
    """随机发牌玩很多局，返回 (平均盈亏, 标准差)。"""
    rng = random.Random(seed)
    xs = []
    for _ in range(games):
        cards = [rng.randint(1, 10) for _ in range(3)]
        t, _ = play(cards, rounds, real, strategy, rng)
        xs.append(float(t))
    mu = sum(xs) / len(xs)
    sd = (sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
    return mu, sd


def simulate_curve(rounds, real, strategy, games=3000, seed=0):
    """随机发牌玩很多局，每局 rounds 轮；三种做法都不看总轮数，所以前 K 轮的盈亏就是"一局 K 轮"的盈亏。
    返回 [K = 1..rounds 时的平均盈亏]。"""
    rng = random.Random(seed)
    acc = [0.0] * rounds
    for _ in range(games):
        cards = [rng.randint(1, 10) for _ in range(3)]
        _, log = play(cards, rounds, real, strategy, rng)
        run = 0.0
        per = [0.0] * rounds
        for r, _i, _m, _a, p in log:
            per[r - 1] += float(p)
        for k in range(rounds):
            run += per[k]
            acc[k] += run
    return [a / games for a in acc]
