"""第 22 题：把社交媒体（推特）上的帖子变成股票收益的预测信号。

整条流水线：原始帖子 → 找出提到哪只股票（$代码）→ 去掉机器人、刷屏和转发 → 给每条打情绪分
→ 按"交易日"归组（注意收盘后的帖子属于下一天）→ 每只股票每天汇总成几个特征 → 截面标准化 → 检验。

帖子和收益都是模拟的（股票代码是虚构的）。模拟时放进了两件事：
  1. 普通用户的看多/看空和一个隐藏的"信息"有关，这个信息会在下一天反映到收益里；
  2. 偶尔有机器人集中刷"$XXX to the moon"，当天把价格推高，第二天回吐。
所以：清洗前的情绪信号会被机器人污染；清洗后才能找到真正的信息。数字不代表真实市场。
"""
import math
import re
from collections import defaultdict

import numpy as np

TICKERS = ["ALFA", "BRVO", "CHRL", "DLTA", "ECHO", "FXTR", "GOLF", "HTEL", "INDI", "JLTT", "KILO", "LIMA",
           "MIKE", "NOVA", "OSCR", "PAPA", "QBEC", "ROMO", "SIRR", "TNGO", "UNIF", "VICT", "WHSK", "XRAY",
           "YANK", "ZULU", "ARGO", "BOLT", "CRUX", "DUNE"]
POS = {"bullish", "buy", "buying", "long", "calls", "moon", "beat", "beats", "upgrade", "strong", "breakout",
       "undervalued", "rally", "green", "rip", "squeeze"}
NEG = {"bearish", "sell", "selling", "short", "puts", "dump", "miss", "missed", "downgrade", "weak", "overvalued",
       "crash", "red", "bagholder", "fade", "puke"}
NEGATORS = {"not", "no", "never", "isnt", "dont", "wont", "cant", "aint"}
CLOSE_CUTOFF = 15 * 60 + 45            # 15:45（美东）：在这之前发的帖子，用来做当天收盘的交易决定

# ---------------- 第 1 步：文本处理 ----------------

def tokens(text):
    """小写，去掉撇号（isn't → isnt），按非字母数字切开。$ 开头的代码单独处理，这里不要。"""
    t = text.lower().replace("'", "")
    return [w for w in re.split(r"[^a-z0-9$]+", t) if w and not w.startswith("$")]


def cashtags(text):
    """找出所有 $代码：$ 后面跟 1 到 5 个字母，后面不能再是字母。转成大写，只保留股票池里的，去重并保持出现顺序。"""
    found = re.findall(r"\$([A-Za-z]{1,5})(?![A-Za-z])", text)
    out = []
    for f in found:
        f = f.upper()
        if f in TICKERS and f not in out:
            out.append(f)
    return out


def sentiment(text):
    """词典打分：看多词 +1、看空词 −1；前面 3 个词以内有否定词（not、no……）就反过来。返回 (看多词数, 看空词数)。"""
    pos = neg = 0
    last_neg = -10                                 # 最近一个否定词的位置
    for k, w in enumerate(tokens(text)):
        if w in NEGATORS:
            last_neg = k
            continue
        s = 1 if w in POS else (-1 if w in NEG else 0)
        if s and k - last_neg <= 3:
            s = -s                                 # "not bullish" 算看空
        if s > 0:
            pos += 1
        elif s < 0:
            neg += 1
    return pos, neg


# ---------------- 第 2 步：清洗 ----------------

def is_spam(followers, account_age_days, n_tags):
    """机器人和刷屏的简单规则：新号（< 30 天）且粉丝很少（< 50）；或者一条里塞了 4 个以上的代码。"""
    return (account_age_days < 30 and followers < 50) or n_tags > 3


def signal_day(day, minute):
    """帖子属于哪个交易日的信号：15:45 之前算当天，之后算下一个交易日（模拟数据里每一天都是交易日）。"""
    return day if minute < CLOSE_CUTOFF else day + 1


# ---------------- 第 3 步：汇总 ----------------

def aggregate(rows, clean=True):
    """rows: (day, minute, author, followers, age, text)。返回 {(信号日, 代码): 特征字典}。
    clean=False 时不做清洗（不去机器人、不去转发、不去重复），用来对比清洗的作用。"""
    acc = defaultdict(lambda: dict(n=0, bull=0, bear=0, wsum=0.0, wtot=0.0, scores=[]))
    seen = set()                                   # (信号日, 规范化文本)：同一天一模一样的内容只算一次
    for day, minute, author, followers, age, text in rows:
        tags = cashtags(text)
        if not tags:
            continue                               # 没提到股票池里的代码
        d = signal_day(day, minute)
        if clean:
            if text.startswith("RT @"):
                continue                           # 转发：不是新的观点
            if is_spam(followers, age, len(re.findall(r"\$[A-Za-z]{1,5}(?![A-Za-z])", text))):
                continue
            key = (d, " ".join(text.lower().split()))
            if key in seen:
                continue                           # 复制粘贴的刷屏
            seen.add(key)
        p, n = sentiment(text)
        s = (p > n) - (p < n)                      # 这条帖子的方向：+1 看多、−1 看空、0 中性
        w = math.log1p(followers)                  # 粉丝越多权重越大，但取对数，防止大 V 一个人说了算
        for tg in tags:
            a = acc[(d, tg)]
            a["n"] += 1
            a["bull"] += s > 0
            a["bear"] += s < 0
            a["wsum"] += w * s
            a["wtot"] += w
            a["scores"].append(s)
    out = {}
    for key, a in acc.items():
        out[key] = dict(n=a["n"], bull=a["bull"], bear=a["bear"],
                        bullishness=math.log((1 + a["bull"]) / (1 + a["bear"])),        # Antweiler-Frank 式的看多程度
                        weighted=a["wsum"] / a["wtot"] if a["wtot"] > 0 else 0.0,        # 按粉丝加权的平均方向
                        disagreement=float(np.std(a["scores"])) if a["n"] > 1 else 0.0)  # 看法分歧
    return out


def to_matrix(agg, n_days, field):
    """把汇总结果摆成 (天 × 股票) 的矩阵；某天某股票没有帖子就是 nan（不是 0：没人讨论和讨论但中性不一样）。"""
    M = np.full((n_days + 1, len(TICKERS)), np.nan)
    col = {t: j for j, t in enumerate(TICKERS)}
    for (d, tg), a in agg.items():
        if d <= n_days:
            M[d, col[tg]] = a[field]
    return M


def abnormal_count(count, window=20):
    """异常讨论量：log(1+帖子数) 减去过去 window 天的平均（没帖子的天按 0 条算）。"""
    x = np.log1p(np.nan_to_num(count))
    out = np.full(x.shape, np.nan)
    for t in range(window, x.shape[0]):
        out[t] = x[t] - x[t - window:t].mean(0)
    return out


# ---------------- 模拟数据 ----------------

def simulate(n_days=250, seed=0, with_authors=False):
    rng = np.random.default_rng(seed)
    N = len(TICKERS)
    info = rng.normal(0, 1, (n_days + 2, N))                 # 每只股票每天的隐藏信息，第 d 天的信息影响第 d+1 天收益
    pump = rng.random((n_days + 2, N)) < 0.03                # 机器人集中刷单的股票-天
    ret = 0.02 * rng.normal(0, 1, (n_days + 2, N))           # 收益：先放噪声
    ret[1:] += 0.004 * info[:-1]                             # 昨天的信息今天兑现
    ret += 0.01 * pump                                       # 被刷的当天涨 1%
    ret[1:] -= 0.02 * pump[:-1]                              # 第二天回吐，而且跌得更多
    authors = [(int(rng.lognormal(5, 1.5)), int(rng.integers(30, 3000)), rng.random() < 0.05) for _ in range(3000)]
    bull_t = ["bullish on ${t}, buying more", "${t} looks strong, calls loaded", "${t} breakout incoming, long",
              "${t} undervalued here, buy the dip", "not selling ${t}, this will rally"]
    bear_t = ["bearish on ${t}, adding puts", "${t} looks weak, selling", "${t} overvalued, short it",
              "${t} going to dump, not buying", "${t} downgrade, red all day"]
    tails = ["", "", " imo", " 🚀", " PT {p}", " target {p}", " lfg", " ngl", " (not advice)", " watching closely",
             " my view", " 📉", " 📈", " tbh", " for the week"]
    neutral_t = ["anyone watching ${t} today?", "${t} earnings next week", "what do you think about ${t}",
                 "${t} volume is interesting", "holding ${t} and ${u} for now"]
    rows = []
    for d in range(n_days + 1):
        for j, tg in enumerate(TICKERS):
            n_h = rng.poisson(6 * (1 + 0.5 * abs(info[d, j])))          # 普通用户的帖子数：有信息的日子讨论更多
            for _ in range(n_h):
                a = int(rng.integers(len(authors)))
                followers, age, skilled = authors[a]
                k = 3.0 if skilled else 0.8
                p_bull = 1 / (1 + math.exp(-k * info[d, j]))            # 信息越正，越可能看多
                u = rng.random()
                if u < 0.35:
                    tpl = neutral_t[rng.integers(5)]
                elif rng.random() < p_bull:
                    tpl = bull_t[rng.integers(5)]
                else:
                    tpl = bear_t[rng.integers(5)]
                text = tpl.replace("{t}", tg).replace("{u}", TICKERS[(j + 1) % N]) + tails[rng.integers(len(tails))].replace("{p}", str(int(rng.integers(10, 300))))
                minute = int(rng.integers(-8 * 60, CLOSE_CUTOFF))       # 前一天 15:45 之后到今天 15:45 之前
                day, minute = (d - 1, minute + 24 * 60) if minute < 0 else (d, minute)
                if day < 0:
                    continue
                rows.append((day, minute, a, followers, age, text))
                if rng.random() < 0.2:                                  # 有 20% 被转发
                    rows.append((day, min(minute + 5, CLOSE_CUTOFF - 1), int(rng.integers(len(authors))), 100, 500, "RT @u" + str(a) + ": " + text))
            if pump[d, j]:
                for b in range(int(rng.integers(30, 80))):              # 机器人：新号、没粉丝、复制粘贴
                    rows.append((d, int(rng.integers(9 * 60 + 30, CLOSE_CUTOFF)), 10000 + b, int(rng.integers(0, 20)),
                                 int(rng.integers(1, 20)), f"${tg} to the moon!!! buy now, squeeze is coming"))
    rows.sort(key=lambda r: (r[0], r[1]))
    if with_authors:
        return rows, ret, authors                                   # authors[a] = (粉丝, 账号天数, 是不是高手)
    return rows, ret


def user_hit_rates(rows, ret):
    """每个作者（不含转发、机器人）有方向的原创帖子里，方向和第二天收益同号的比例。返回 {作者: (命中, 总数)}。"""
    col = {t: j for j, t in enumerate(TICKERS)}
    stats = defaultdict(lambda: [0, 0])
    for day, minute, author, followers, age, text in rows:
        if text.startswith("RT @") or author >= 10000:
            continue
        tags = cashtags(text)
        if len(tags) != 1:
            continue
        p, n = sentiment(text)
        s = (p > n) - (p < n)
        d = signal_day(day, minute)
        if s == 0 or d + 1 >= ret.shape[0]:
            continue
        r = ret[d + 1, col[tags[0]]]
        stats[author][0] += (s * r) > 0
        stats[author][1] += 1
    return dict(stats)
