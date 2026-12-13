"""建塔、招募、摧毁（第 142 题）。高度以 5 为单位：Hero 目标 a 格（25 → 5），Villain 目标 b 格（20 → 4）。
状态 (hH, wH, hV, wV, 轮到谁, dH, dV)：两座塔的高度、两人的工人数、已用的摧毁次数。
工人数到了目标格数以后再多也没用（一次建造就够），所以封顶。"""
from functools import lru_cache

INF = 10 ** 9


def moves(s, a, b, dl=None, hero_can_build=True):
    """当前玩家的三种动作。返回 [(动作名, 下一个状态或 'WIN')]。dl：每人摧毁次数上限（None 表示不限）。"""
    hH, wH, hV, wV, tu, dH, dV = s
    out = []
    if tu == "H":
        if hero_can_build:
            out.append(("建", "WIN" if hH + wH >= a else (hH + wH, wH, hV, wV, "V", dH, dV)))
        out.append(("招", (hH, min(wH + 1, a), hV, wV, "V", dH, dV)))
        if dl is None or dH < dl:
            out.append(("毁", (hH, wH, 0, wV, "V", dH + (dl is not None), dV)))
    else:
        out.append(("建", "WIN" if hV + wV >= b else (hH, wH, hV + wV, wV, "H", dH, dV)))
        out.append(("招", (hH, wH, hV, min(wV + 1, b), "H", dH, dV)))
        if dl is None or dV < dl:
            out.append(("毁", (0, wH, hV, wV, "H", dH, dV + (dl is not None))))
    return out


def solve(a, b, dl=None, hero_can_build=True):
    """倒推（逆向分析）：对每个状态算“Hero 能在几步之内强制赢”和“Villain 能在几步之内强制赢”（步 = 单方行动）。
    两人都不能强制赢的状态是和棋：可以无限拖下去，期限到了谁默认赢谁就赢。"""
    ds = [0] if dl is None else range(dl + 1)
    S = [(hH, wH, hV, wV, tu, dH, dV) for hH in range(a) for wH in range(1, a + 1) for hV in range(b)
         for wV in range(1, b + 1) for tu in "HV" for dH in ds for dV in ds]
    M = {s: moves(s, a, b, dl, hero_can_build) for s in S}
    dist = {}
    for P in "HV":
        d = {s: INF for s in S}
        k = 0
        while True:
            k += 1
            new = []
            for s in S:
                if d[s] < INF:
                    continue
                nxt = [m for _, m in M[s]]
                if s[4] == P:                       # 轮到 P：有一步能赢或者走到“k−1 步内 P 赢”的状态
                    ok = any(m == "WIN" or d[m] <= k - 1 for m in nxt)
                else:                               # 轮到对手：每一步都走到“k−1 步内 P 赢”的状态
                    ok = all(m != "WIN" and d[m] <= k - 1 for m in nxt)
                if ok:
                    new.append(s)
            if not new and k > 2 * (a + b) + 10:
                break
            for s in new:
                d[s] = k
        dist[P] = d
    return dist


def start(first="H"):
    return (0, 1, 0, 1, first, 0, 0)


def outcome(a, b, T=100, default="V", first="H", dl=None):
    """期限 T（单方行动总数）、超时默认胜者 default 时的结果：(胜者, 方式, 步数)。"""
    dist = solve(a, b, dl)
    s = start(first)
    h, v = dist["H"][s], dist["V"][s]
    if h <= T:                                   # Hero 能在期限内强制赢
        return ("Hero", "强制获胜", h)
    if v <= T:                                   # Villain 能在期限内强制赢
        return ("Villain", "强制获胜", v)
    return ("Hero" if default == "H" else "Villain", "超时默认", T)   # 和棋：拖到期限


def pv(a, b, first="H", dl=None, winner="V", plies=20):
    """强制获胜一方的最快路线：赢的一方挑剩余步数最少的动作，输的一方挑最多的。"""
    dist = solve(a, b, dl)[winner[0]]
    s = start(first)
    out = []
    for _ in range(plies):
        opts = moves(s, a, b, dl)
        def left(m):
            return 0 if m == "WIN" else dist[m]
        if s[4] == winner[0]:
            name, m = min(opts, key=lambda o: (left(o[1]) if (o[1] == "WIN" or dist[o[1]] < INF) else INF))
        else:
            name, m = max(opts, key=lambda o: -1 if o[1] == "WIN" else left(o[1]))
        out.append((s[4], name, s))
        if m == "WIN":
            break
        s = m
    return out


def threat_cap(j):
    """从 0 高、1 个工人出发走 j 步，塔高 + 工人数最多是多少：先招 r 次再建 j − r 次，(1 + r)(j + 1 − r) 的最大值 = ⌊(j+2)²/4⌋。"""
    return (j + 2) ** 2 // 4


def villain_strategy(s, a=5, b=4):
    """原题里 Villain 的策略：能赢就赢；Hero 下一步能赢（塔高 + 工人 ≥ a）就摧毁；工人不到 2 就招；否则建。"""
    hH, wH, hV, wV = s[:4]
    if hV + wV >= b:
        return "建"
    if hH + wH >= a and wH < a:
        return "毁"
    if wV < 2:
        return "招"
    return "建"


def hero_strategy_default_h(s, a=5, b=4):
    """超时 Hero 赢时 Hero 的策略：能赢就赢；Villain 下一步能赢就摧毁；工人不到 3 就招；否则建（每步都威胁）。"""
    hH, wH, hV, wV = s[:4]
    if hH + wH >= a:
        return "建"
    if hV + wV >= b and wV < b:
        return "毁"
    if wH < 3:
        return "招"
    return "建"


def can_beat_fixed(strategy, fixed_player, a, b, T=100):
    """对手（另一方）在 T 步之内能不能打败一个固定的策略？用记忆化搜索（对手选最好的）。"""
    @lru_cache(maxsize=None)
    def go(s, t):
        if t >= T:
            return False
        opts = dict(moves(s, a, b))
        if s[4] == fixed_player:
            m = opts[strategy(s, a, b)]
            return False if m == "WIN" else go(m, t + 1)
        return any(m == "WIN" or go(m, t + 1) for m in opts.values())
    return go(start("H"), 0)


def line(a, b, policyH, policyV, plies=14, first="H"):
    """按两个策略走若干步，记录每步的动作和状态（用来画图、列表）。"""
    s = start(first)
    rows = []
    for t in range(plies):
        pol = policyH if s[4] == "H" else policyV
        act = pol(s, a, b)
        m = dict(moves(s, a, b))[act]
        rows.append((t + 1, s[4], act, s))
        if m == "WIN":
            rows.append((t + 2, "结束", s[4] + " 赢", s))
            break
        s = m
    return rows


def hero_greedy(s, a=5, b=4):
    """Hero 的“抢工人”尝试：能赢就赢；Villain 威胁就摧毁；否则招（用来展示原题里 Hero 被拖住）。"""
    hH, wH, hV, wV = s[:4]
    if hH + wH >= a:
        return "建"
    if hV + wV >= b and wV < b:
        return "毁"
    return "招"
