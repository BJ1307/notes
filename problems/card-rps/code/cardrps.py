"""购买卡牌与石头剪刀布：三阶段游戏的精确求解（本页的完整规则见 index.qmd 第 0 节）。

点数：每次抛硬币，正面你 +1，反面对手 +1（公平硬币）。
牌：立即获胜牌 30 点（买下立刻赢 100），石头、布、剪刀各一张，每张 10 点。
第一阶段：每次抛完，先由刚得分的人选择买不买，再由另一个人选择。有人买行动牌就进入第二阶段。
第二阶段：再抛 5 次（只加点不买牌），然后从“没触发的人”开始轮流买，每次最多买一张或不买，
         连续两次都不买就结束（立即获胜牌仍然可以买）。
第三阶段：双方同时从自己的牌里出一张。每张牌只有一份，所以结果由谁有哪些牌决定；
         一方没牌而另一方有牌，有牌的赢；都没牌，平局各 50。
所有收益都是“你”的期望收益（赢 100、平 50、输 0），对手的是 100 减去它。"""
from functools import lru_cache
from math import comb

WIN, TIE, LOSE = 100, 50, 0
BEATS = {0: 2, 1: 0, 2: 1}            # 0 石头、1 布、2 剪刀；BEATS[c] = c 能赢的那张
NAMES = ["石头", "布", "剪刀"]


def rps(mine, theirs):
    """第三阶段：mine、theirs 是两人各自拥有的牌（集合）。返回我的收益。"""
    if not mine and not theirs:
        return TIE
    if not theirs:
        return WIN
    if not mine:
        return LOSE
    if any(all(BEATS[a] == b for b in theirs) for a in mine):   # 我有一张牌能赢对方所有的牌
        return WIN
    if any(all(BEATS[b] == a for a in mine) for b in theirs):
        return LOSE
    raise ValueError("每张牌只有一份时不会出现这种情况")


@lru_cache(maxsize=None)
def buy_game(p_me, p_op, mine, theirs, instant, my_turn, passes):
    """第二阶段的轮流购买（没有运气，双方都选最好的）。返回“我”的收益。
    p_me、p_op：点数；mine、theirs：各自的牌（frozenset）；instant：立即获胜牌还在不在；
    my_turn：轮到谁；passes：连续不买的次数（到 2 结束，进入第三阶段）。"""
    if passes == 2:
        return rps(mine, theirs)
    pts = p_me if my_turn else p_op
    left = [c for c in range(3) if c not in mine and c not in theirs]
    options = [buy_game(p_me, p_op, mine, theirs, instant, not my_turn, passes + 1)]     # 不买
    if instant and pts >= 30:
        options.append(WIN if my_turn else LOSE)                                          # 买立即获胜牌
    if pts >= 10:
        for c in left:                                                                    # 买一张行动牌
            if my_turn:
                options.append(buy_game(p_me - 10, p_op, mine | {c}, theirs, instant, False, 0))
            else:
                options.append(buy_game(p_me, p_op - 10, mine, theirs | {c}, instant, True, 0))
    return max(options) if my_turn else min(options)


def trigger_value(a, b, who="me", first="other", F=5, p=0.5):
    """第一阶段在点数 (a, b) 时，who 买一张行动牌触发第二阶段。返回“我”的期望收益。
    first="other"：第二阶段从没触发的人开始买；first="trigger"：从触发的人开始。
    F：第二阶段先抛几次（原题 5）；p：每次我得分的概率（原题 1/2）。"""
    total = 0.0
    for h in range(F + 1):                                # F 次里正面（我得分）h 次
        pr = comb(F, h) * p ** h * (1 - p) ** (F - h)
        if who == "me":
            pm, po, mine, theirs = a - 10 + h, b + F - h, frozenset({0}), frozenset()
            my_turn = first == "trigger"
        else:
            pm, po, mine, theirs = a + h, b - 10 + F - h, frozenset(), frozenset({0})
            my_turn = first == "other"
        total += pr * buy_game(pm, po, mine, theirs, True, my_turn, 0)
    return total


def solve(first="other", F=5, p=0.5):
    """第一阶段的动态规划。V[(a,b)]：抛硬币前点数 (a, b) 时我的期望收益。
    act[(a,b,mover)]：刚抛完、轮到 mover（"me"/"op"）选择时，他买不买（True = 触发）。"""
    V, act = {}, {}

    def after_flip(a, b, winner):
        """刚抛完，点数 (a, b)，winner 先选，另一个人后选。"""
        if a >= 30:
            return WIN
        if b >= 30:
            return LOSE
        cont = V[(a, b)]                                   # 都不买：继续抛
        order = ["me", "op"] if winner == "me" else ["op", "me"]
        # 后选的人：比较触发和继续
        second = order[1]
        val2 = cont
        if (a if second == "me" else b) >= 10:
            tv = trigger_value(a, b, second, first, F, p)
            if (second == "me" and tv > cont) or (second == "op" and tv < cont):
                val2 = tv
                act[(a, b, second, "second")] = True
        # 先选的人：比较触发和“交给后选的人”
        first_mover = order[0]
        val1 = val2
        if (a if first_mover == "me" else b) >= 10:
            tv = trigger_value(a, b, first_mover, first, F, p)
            if (first_mover == "me" and tv > val2) or (first_mover == "op" and tv < val2):
                val1 = tv
                act[(a, b, first_mover, "first")] = True
        return val1

    for tot in range(58, -1, -1):                          # 点数总和越大越靠后，从后往前算
        for a in range(max(0, tot - 29), min(29, tot) + 1):
            b = tot - a
            V[(a, b)] = p * after_flip(a + 1, b, "me") + (1 - p) * after_flip(a, b + 1, "op")
    return V, act


def trigger_win_prob(a, b):
    """公式检查：我在 (a, b) 触发、对手先买时我赢的概率。对手 n 点、我 t 点（5 次之后）：
    对手 n ≥ 30 → 买立即获胜牌；否则 n ≥ 10 且我 t < 10 → 对手买克制我的牌，我无法回应；其余我赢。"""
    p = 0.0
    for h in range(6):
        t, n = a - 10 + h, b + 5 - h
        lose = n >= 30 or (n >= 10 and t < 10)
        p += comb(5, h) / 32 * (0 if lose else 1)
    return p


def classify(V, a, b, first="other", eps=1e-9, F=5, p=0.5):
    """我刚得分、先选择时，在 (a, b) 触发和不触发（交给对手选，再继续）相比：
    返回 "must"（触发严格更好）、"tie"（一样好）、"no"（触发更差）、"na"（点数不够）。"""
    if a < 10:
        return "na"
    tv = trigger_value(a, b, "me", first, F, p)
    # 不触发：对手（后选）在 (a, b) 的最优反应
    cont = V[(a, b)]
    if b >= 10:
        cont = min(cont, trigger_value(a, b, "op", first, F, p))
    if tv > cont + eps:
        return "must"
    if tv > cont - eps:
        return "tie"
    return "no"


def sure_win(a, b):
    """公式：在 (a, b) 触发一定赢 ⇔ a ≥ 10、b ≤ 24，且 (b ≤ 4 或 a ≥ 20)。"""
    return a >= 10 and b <= 24 and (b <= 4 or a >= 20)


def forward(V, first="other", eps=1e-9, F=5, p=0.5):
    """按最优策略（一样好时选择触发）从 (0, 0) 往前推概率：
    返回 立即获胜牌结束的概率、我触发的概率、对手触发的概率、触发时点数的分布。"""
    prob = {(0, 0): 1.0}
    out = {"instant": 0.0, "me": 0.0, "op": 0.0, "where": {}}
    for tot in range(0, 59):
        for a in range(max(0, tot - 29), min(29, tot) + 1):
            b = tot - a
            pr = prob.get((a, b), 0.0)
            if pr == 0:
                continue
            for (na, nb, w, pw) in ((a + 1, b, "me", p), (a, b + 1, "op", 1 - p)):
                q = pr * pw
                if na >= 30 or nb >= 30:
                    out["instant"] += q
                    continue
                cont = V[(na, nb)]
                order = [w, "op" if w == "me" else "me"]
                done = False
                for mover in order:
                    pts = na if mover == "me" else nb
                    if pts < 10:
                        continue
                    tv = trigger_value(na, nb, mover, first, F, p)
                    # 后选的人如果不触发就继续；先选的人比较的是“后选的人的最优反应”
                    if mover == order[0]:
                        other = order[1]
                        ref = cont
                        if (na if other == "me" else nb) >= 10:
                            to = trigger_value(na, nb, other, first, F, p)
                            ref = max(cont, to) if other == "me" else min(cont, to)
                    else:
                        ref = cont
                    good = tv >= ref - eps if mover == "me" else tv <= ref + eps
                    if good:
                        out[mover] += q
                        out["where"][(na, nb, mover)] = out["where"].get((na, nb, mover), 0) + q
                        done = True
                        break
                if not done:
                    prob[(na, nb)] = prob.get((na, nb), 0.0) + q
    return out


def race(n, p=0.5):
    """拓展：两人比谁先拿到 n 分（每次我得分的概率 p）时我赢的概率。"""
    q = 1 - p
    return sum(comb(n - 1 + k, k) * p ** n * q ** k for k in range(n))
