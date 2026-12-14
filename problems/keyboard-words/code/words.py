"""随机打字数单词：每个键独立，字母的概率 p、空格的概率 q = 1 − p。单词 = 一段连续的字母（两边是空格或开头结尾）。

两种数法（都只用期望的线性）：
  单词数 = 单词开头的个数：第 1 位是字母算一个开头；第 i 位（i ≥ 2）是字母、第 i − 1 位是空格也算一个开头。
          E = p + (n − 1) q p。
  单词数 = 字母个数 − 相邻“字母字母”的对数：E = n p − (n − 1) p²（同一个数）。
"""
from fractions import Fraction as F
from itertools import product


def expected_words(n, p):
    p = F(p)
    return p + (n - 1) * (1 - p) * p


def count_words(s):
    """s 是 'L'/'S' 的串（字母/空格），数单词。"""
    return sum(1 for i, c in enumerate(s) if c == "L" and (i == 0 or s[i - 1] == "S"))


def brute(n, p, cond=None):
    """枚举全部 2^n 种字母/空格的样子，按概率加权：E[单词数 | cond]。cond 是 {位置(从 1 数): 'L' 或 'S'}。"""
    p = F(p); q = 1 - p
    num = den = F(0)
    for s in product("LS", repeat=n):
        if cond and any(s[i - 1] != c for i, c in cond.items()):
            continue
        w = F(1)
        for c in s:
            w *= p if c == "L" else q
        num += w * count_words(s); den += w
    return num / den


def conditional(n, p, cond):
    """用“单词开头”的数法直接算：每个位置 i 是开头的概率，在给定的位置上用确定的值。"""
    p = F(p); q = 1 - p
    pr = lambda i, c: (F(1) if cond.get(i) == c else F(0)) if i in cond else (p if c == "L" else q)   # noqa: E731
    tot = pr(1, "L")
    for i in range(2, n + 1):
        tot += pr(i, "L") * pr(i - 1, "S")
    return tot


def market_centres(s, p=F(3, 4)):
    """逐个揭开字符（s 是 'L'/'S' 串），每揭开一个以后的条件期望（报价中心）。第 0 个是揭开前。"""
    n = len(s); p = F(p); q = 1 - p
    out = [expected_words(n, p)]
    for k in range(1, n + 1):
        started = count_words(s[:k])
        if k == n:
            out.append(F(started)); continue
        nxt = p if s[k - 1] == "S" else F(0)            # 第 k + 1 位成为开头：要求第 k 位是空格
        out.append(started + nxt + (n - k - 1) * q * p)
    return out


def hedge_bets(k, last, n, p=F(3, 4)):
    """3:1 的公平下注（每个键概率 1/4）：揭开第 k + 1 个字符之前，让“下注盈亏 + 之后的条件期望”对每个结果都一样。
    last = 'L'、'S' 或 None（还没有字符）。返回 (每个字母上的注, 空格上的注)。
    设字母时下注盈亏 v_L、空格时 v_S：公平要求 3 v_L + v_S = 0，持平要求 v_L + c_L = v_S + c_S，解得 v_L = (c_S − c_L)/4。
    押每个字母 b：字母时 +b、空格时 −3b；押空格 s：空格时 +3s、字母时 −s。"""
    cL = market_after(k, last, "L", n, p); cS = market_after(k, last, "S", n, p)
    vL = (cS - cL) / 4
    return (vL, F(0)) if vL >= 0 else (F(0), -vL)


def play_hedged(s, p=F(3, 4)):
    """对手（交易员）任意选字符串 s（'L'/'S'），你每一步按 hedge_bets 下注。返回 (单词数, 下注盈亏, 合计)。"""
    n = len(s); pnl = F(0); last = None
    for k in range(n):
        bL, bS = hedge_bets(k, last, n, p)
        c = s[k]
        if c == "L":
            pnl += bL - bS                     # 字母：押字母的净赢 bL，押空格的输 bS
        else:
            pnl += -3 * bL + 3 * bS
        last = c
    w = count_words(s)
    return w, pnl, w + pnl


def market_after(k, last, nxt, n, p=F(3, 4)):
    """前 k 个字符最后一个是 last 时，第 k + 1 个是 nxt 以后，条件期望的变化部分（不含已经确定的开头数）。"""
    p = F(p); q = 1 - p
    start = 1 if (nxt == "L" and last in (None, "S")) else 0
    m = k + 1
    if m == n:
        return F(start)
    return start + (p if nxt == "S" else F(0)) + (n - m - 1) * q * p


def conditional_sd(prefix, n=10, p=F(3, 4)):
    """已经揭开 prefix（'L'/'S' 串）以后，最终单词数的条件标准差（枚举剩下的位置）。"""
    p = F(p); q = 1 - p
    k = len(prefix)
    m1 = m2 = tot = F(0)
    for rest in product("LS", repeat=n - k):
        s = prefix + "".join(rest)
        w = F(1)
        for c in rest:
            w *= p if c == "L" else q
        x = count_words(s)
        m1 += w * x; m2 += w * x * x; tot += w
    m1 /= tot; m2 /= tot
    return float(m2 - m1 * m1) ** 0.5


def path_table(s, p=F(3, 4)):
    """示例路径：每一步揭开前的下注、揭开的字符、揭开后的报价中心、买卖价、累计下注盈亏。"""
    n = len(s)
    c = market_centres(s, p)
    rows, pnl, last = [], F(0), None
    for k in range(n):
        bL, bS = hedge_bets(k, last, n, p)
        ch = s[k]
        pnl += (bL - bS) if ch == "L" else (-3 * bL + 3 * bS)
        rows.append(dict(k=k + 1, bet_letters=bL, bet_space=bS, ch=ch, centre=c[k + 1], bid=c[k + 1] - F(1, 10), ask=c[k + 1] + F(1, 10),
                         pnl=pnl, total=pnl + c[k + 1]))
        last = ch
    return rows


# ---------- 拓展：赔率 r:1 时交易员挑字符，最多能保底多少 ----------

def guarantee_odds(n=10, r=3):
    """每一步在三个字母上各押 b_L、在空格上押 b_S（押中赢 r 倍，押错输掉本金）。
    出字母时赌注盈亏 v_L = (r − 2)b_L − b_S，出空格时 v_S = r·b_S − 3b_L。
    交易员挑字符，你最大化最坏情况：V(状态) = max_b min(v_L + V(字母), v_S + V(空格))。
    最优在三个顶点之一：不押；只押空格并让两边相等；只押字母并让两边相等。"""
    from functools import lru_cache
    r = F(r)

    @lru_cache(maxsize=None)
    def V(k, last_letter, words):
        if k == n:
            return F(words)
        VL = V(k + 1, True, words + (0 if last_letter else 1))
        VS = V(k + 1, False, words)
        best = min(VL, VS)
        bS = (VL - VS) / (r + 1)                       # 只押空格
        if bS > 0:
            best = max(best, VL - bS)
        bL = (VS - VL) / (r + 1)                       # 只押字母
        if bL > 0:
            best = max(best, VL + (r - 2) * bL)
        return best

    return V(0, False, 0)


# ---------- 拓展：方差和分布 ----------

def variance_formula(n, p):
    """拓展 1：单词数 = Σ I_i（I_1 = 第 1 位是字母，I_i = 第 i − 1 位空格且第 i 位字母）。
    相邻的 I_i、I_{i+1} 不能同时为 1（第 i 位不能既是字母又是空格），协方差 −E[I_i]E[I_{i+1}]；隔开的独立。"""
    p = F(p); q = 1 - p
    e = [p] + [q * p] * (n - 1)
    var = sum(x * (1 - x) for x in e)
    var -= 2 * sum(e[i] * e[i + 1] for i in range(n - 1))
    return var


def distribution(n, p):
    """拓展 2：单词数的精确分布。从左往右，状态是（上一位是不是字母，已经有几个单词）。"""
    p = F(p); q = 1 - p
    st = {(False, 0): F(1)}                            # 开头之前当作“空格”
    for _ in range(n):
        new = {}
        for (last, k), w in st.items():
            kL = k + (0 if last else 1)                  # 这一位是字母：前面是空格就多一个开头
            new[(True, kL)] = new.get((True, kL), 0) + w * p
            new[(False, k)] = new.get((False, k), 0) + w * q
        st = new
    out = {}
    for (last, k), w in st.items():
        out[k] = out.get(k, 0) + w
    return dict(sorted(out.items()))


def brute_moments(n, p):
    """枚举 2^n 种样子，算单词数的均值和方差。"""
    p = F(p); q = 1 - p
    m1 = m2 = F(0)
    for s in product("LS", repeat=n):
        w = F(1)
        for c in s:
            w *= p if c == "L" else q
        k = count_words(s)
        m1 += w * k; m2 += w * k * k
    return m1, m2 - m1 * m1
