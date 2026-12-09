"""TWAP 母单识别：讲义里用到的所有函数。

成交流（tape）是一张表：t（秒）、side（+1 买方主动，−1 卖方主动）、qty（手）、price，
模拟数据还多一列 parent（属于哪张母单，−1 表示背景成交）。
按面试官的设定，一张子单 = 一笔市价单 = 成交流里的一行。
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIZE_PMF = pd.read_csv(HERE.parent / "results" / "size_pmf.csv")   # 第 4 题真实成交的每笔手数分布


# ---------------------------------------------------------------- 模拟成交流
def background(duration, rate, rng, buy_share=0.5, pmf=SIZE_PMF):
    """背景成交：泊松到达（平均每秒 rate 笔），方向随机，手数按真实分布抽，价格做随机游走（单位 tick）。"""
    n = rng.poisson(rate * duration)
    t = np.sort(rng.uniform(0, duration, n))
    side = np.where(rng.random(n) < buy_share, 1, -1)
    qty = rng.choice(pmf.qty.to_numpy(), size=n, p=pmf.p.to_numpy())
    return pd.DataFrame({"t": t, "side": side, "qty": qty, "parent": -1})


def twap_children(t0, dt, q, m, side, pid, rng=None, jitter=0.0, miss=0.0):
    """一张 TWAP 母单的子单：从 t0 开始每 dt 秒一笔、每笔 q 手、共 m 笔。
    jitter：每笔时间在 ±jitter 秒内均匀抖动；miss：每笔以这个概率没出现在数据里（比如没成交、被拆开、漏记）。"""
    t = t0 + dt * np.arange(m)
    if jitter:
        t = t + rng.uniform(-jitter, jitter, m)
    keep = np.ones(m, bool) if not miss else rng.random(m) >= miss
    return pd.DataFrame({"t": t[keep], "side": side, "qty": q, "parent": pid})


def make_tape(duration, rate, parents, rng, **kw):
    """背景 + 若干母单。parents 是字典列表：t0, dt, q, m, side（可选 jitter, miss）。"""
    parts = [background(duration, rate, rng, **kw)]
    for pid, p in enumerate(parents):
        parts.append(twap_children(p["t0"], p["dt"], p["q"], p["m"], p["side"], pid, rng,
                                   p.get("jitter", 0.0), p.get("miss", 0.0)))
    tape = pd.concat(parts, ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)
    steps = rng.choice([-1, 0, 0, 0, 1], size=len(tape))                # 价格：简单的随机游走
    tape["price"] = 10000 + 5 * np.cumsum(steps)
    return tape[["t", "side", "price", "qty", "parent"]]


# ---------------------------------------------------------------- 间隔直方图
def pair_lags(times, maxlag):
    """同一组成交里，所有相隔不超过 maxlag 秒的两两时间差。"""
    times = np.sort(np.asarray(times))
    out = []
    for i in range(len(times)):
        j = np.searchsorted(times, times[i] + maxlag, side="right")
        out.append(times[i + 1:j] - times[i])
    return np.concatenate(out) if out else np.array([])


# ---------------------------------------------------------------- 固定间隔下的最长链（图上的动态规划）
def longest_chain_fixed_dt(times, dt, tol):
    """间隔 dt 已知时：每笔成交是一个点，t_j − t_i 落在 [dt − tol, dt + tol] 就连一条 i → j 的边。
    按时间顺序做动态规划：L[j] = 1 + max L[i]（i 是 j 的前驱），没有前驱时 L[j] = 1。
    返回 (L, prev)：每个点结尾的最长链长度，以及链上的前一个点（−1 表示没有）。"""
    t = np.asarray(times)
    n = len(t)
    L = np.ones(n, int)
    prev = np.full(n, -1)
    lo = np.searchsorted(t, t - dt - tol, side="left")                  # 前驱只可能在这个下标区间里
    hi = np.searchsorted(t, t - dt + tol, side="right")
    for j in range(n):
        for i in range(lo[j], min(hi[j], j)):
            if L[i] + 1 > L[j]:
                L[j], prev[j] = L[i] + 1, i
    return L, prev


def backtrack(prev, end):
    """从链尾沿 prev 往回走，得到整条链（按时间顺序）。"""
    chain = [end]
    while prev[chain[-1]] >= 0:
        chain.append(prev[chain[-1]])
    return chain[::-1]


# ---------------------------------------------------------------- 间隔未知：用每一对成交当"种子"去延伸
def find_chains(times, tol, m_min, minlag=0.5, maxlag=120.0, refit=True):
    """在一组同方向、同手数的成交里找所有等间隔链。

    任取两笔成交 i < j，它们的时间差就是一个候选间隔 b；从 j 出发，在"上一笔 + b"附近（±tol）找下一笔，
    一直延伸到找不到为止。tol 管的是相邻两笔的间隔能偏离多少：子单时间各自抖动 ±δ 时，相邻间隔会在 b ± 2δ 之间，
    所以 tol 取 2δ。refit=True 时，每接上一笔，就用已经接上的所有成交拟合 t ≈ a + b·k（k 是第几笔），
    更新间隔 b；子单有抖动时，第一对给出的间隔可能偏得多，越往后估计越准。
    为了不重复，只从"真正的起点"出发：i 往前一个间隔的地方不能还有成交。
    最后按长度从长到短挑，和已挑中的链共用成交的就不要（剥洋葱）。
    返回 [(下标列表, 间隔)]。"""
    t = np.asarray(times)
    n = len(t)

    def near(x):                                                         # 离 x 最近、且在 ±tol 内的成交下标
        k = np.searchsorted(t, x - tol)
        best, bd = -1, tol
        while k < n and t[k] <= x + tol:
            if abs(t[k] - x) <= bd:
                best, bd = k, abs(t[k] - x)
            k += 1
        return best

    cand = []
    for i in range(n):
        j0 = np.searchsorted(t, t[i] + minlag)
        j1 = np.searchsorted(t, t[i] + maxlag, side="right")
        for j in range(j0, j1):
            L = t[j] - t[i]
            if near(t[i] - L) >= 0:                                      # 不是起点：前面还能接
                continue
            chain = [i, j]
            b = L
            while True:
                k = near(t[chain[-1]] + b)
                if k < 0 or k <= chain[-1]:
                    break
                chain.append(k)
                if refit:                                                # 最小二乘重新估计间隔 b（直线的斜率）
                    b = np.polyfit(np.arange(len(chain)), t[chain], 1)[0]
            if len(chain) >= m_min:
                cand.append((chain, b))
    cand.sort(key=lambda c: -len(c[0]))
    used, out = set(), []
    for chain, b in cand:
        if used.isdisjoint(chain):
            out.append((chain, float(b)))
            used.update(chain)
    return out


def chain_surprise(t_group, chain, tol, n_dt, window=None):
    """一条链有多"不像巧合"：纯背景里碰巧出现一条这么长的链的期望个数（越小越可信）。

    关键是背景速率在哪里量。成交是扎堆的：一阵爆发里几十笔挤在十几秒内，什么间隔的链都容易凑出来。
    所以速率只在链本身覆盖的那段时间里量（前后各多看 window 秒，缺省为一个间隔），并且不算链上的成交。"""
    t = np.asarray(t_group)
    start, end = t[chain[0]], t[chain[-1]]
    if window is None:
        window = (end - start) / max(len(chain) - 1, 1)
    inwin = (t >= start - window) & (t <= end + window)
    others = inwin.sum() - len(chain)
    lam = max(others, 1) / (end - start + 2 * window)
    p = 1 - np.exp(-2 * tol * lam)
    return n_dt * len(t) * p ** (len(chain) - 1)


def detect(tape, tol=0.05, m_min=6, minlag=0.5, maxlag=120.0, refit=True, alpha=None):
    """在整张成交流里找 TWAP：先按（方向，手数）分组（一张子单 = 一行，同一张母单的子单方向和手数都相同），
    每组里找等间隔链。alpha 不为空时，再用局部速率检验每条链，只留下"纯背景里期望出现次数 < alpha"的链。
    返回每条链一行：方向、每笔手数、间隔、笔数、起止时间、意外程度、对应的成交行号。"""
    rows = []
    n_dt = (maxlag - minlag) / (2 * tol)                                 # 等效试了多少个不同的间隔
    for (side, qty), g in tape.groupby(["side", "qty"]):
        g = g.sort_values("t")
        t = g.t.to_numpy()
        for chain, dt in find_chains(t, tol, m_min, minlag, maxlag, refit):
            sur = chain_surprise(t, chain, tol, n_dt)
            if alpha is not None and sur >= alpha:
                continue
            rows.append(dict(side=side, qty=qty, dt=dt, m=len(chain), start=t[chain[0]], end=t[chain[-1]],
                             surprise=sur, rows=g.index.to_numpy()[chain]))
    return pd.DataFrame(rows, columns=["side", "qty", "dt", "m", "start", "end", "surprise", "rows"])


def score(det, tape):
    """和真实答案比：召回率 = 被检出的子单 / 全部子单；精确率 = 检出的成交里真是子单的比例；每张母单是否被找到。"""
    truth = tape.parent.to_numpy()
    found = np.concatenate(det.rows.to_list()) if len(det) else np.array([], int)
    is_child = truth >= 0
    recall = np.isin(np.where(is_child)[0], found).mean() if is_child.any() else np.nan
    precision = (truth[found] >= 0).mean() if len(found) else np.nan
    per_parent = {pid: np.isin(np.where(truth == pid)[0], found).mean() for pid in np.unique(truth[is_child])}
    return recall, precision, per_parent


# ---------------------------------------------------------------- 考场版：二十几行写完
from collections import defaultdict
import bisect


def find_twaps(trades, tol=0.05, m_min=6, maxlag=120.0):
    """trades: [(t, side, qty), ...]。返回 [(side, qty, 间隔, [时间...]), ...]。"""
    groups = defaultdict(list)
    for t, side, qty in trades:
        groups[(side, qty)].append(t)                   # 一张子单 = 一行：按（方向，数量）分组
    found = []
    for key, ts in groups.items():
        ts.sort()
        def near(x):                                    # 在 x ± tol 里找一笔成交，返回下标或 -1
            k = bisect.bisect_left(ts, x - tol)
            return k if k < len(ts) and ts[k] <= x + tol else -1
        cand = []
        for i in range(len(ts)):
            for j in range(i + 1, bisect.bisect_right(ts, ts[i] + maxlag)):
                b = ts[j] - ts[i]                       # 候选间隔
                if near(ts[i] - b) >= 0:                # 前面还能接：不是起点
                    continue
                chain = [i, j]
                while (k := near(ts[chain[-1]] + b)) > chain[-1]:
                    chain.append(k)
                if len(chain) >= m_min:
                    cand.append(chain)
        used = set()
        for chain in sorted(cand, key=len, reverse=True):   # 从长到短，剥洋葱
            if used.isdisjoint(chain):
                used.update(chain)
                found.append((*key, ts[chain[1]] - ts[chain[0]], [ts[i] for i in chain]))
    return found


# ---------------------------------------------------------------- 多长的链才不是巧合
def expected_false_chains(n, rate, tol, m, n_dt=1):
    """纯背景（泊松，同方向同手数的成交每秒 rate 笔）里，长度至少 m 的等间隔链大约有几条。
    一笔成交在"间隔 dt 处 ±tol"的窗口里碰巧有下一笔的概率 p = 1 − exp(−2·tol·rate)；
    要连续碰巧 m − 1 次，概率 p^(m−1)；起点有 n 个，候选间隔有 n_dt 个（试了多少个间隔就要乘多少）。"""
    p = 1 - np.exp(-2 * tol * rate)
    return n_dt * n * p ** (m - 1)


def m_min_for(n, rate, tol, n_dt, alpha=0.05):
    """让"纯背景里出现假链"的期望个数不超过 alpha 的最短链长。"""
    p = 1 - np.exp(-2 * tol * rate)
    return int(np.ceil(1 + np.log(alpha / (n_dt * n)) / np.log(p)))


# ---------------------------------------------------------------- 什么时候能判断母单结束了
def alive_posterior(j, rho, miss):
    """已经连续 j 个"该来的时刻"没看到子单时，母单仍在继续的后验概率。

    模型：每到一个时刻，母单以概率 rho 继续（发一笔子单），否则结束；子单以概率 miss 没出现在数据里。
    P(仍在继续且连漏 j 次) = (rho·miss)^j；P(这 j 个时刻里已经结束) = Σ_{i<j} (rho·miss)^i (1 − rho)。"""
    a = (rho * miss) ** j
    ended = (1 - rho) * (1 - (rho * miss) ** j) / (1 - rho * miss) if rho * miss < 1 else (1 - rho) * j
    return a / (a + ended)


def slots_to_declare(rho, miss, threshold=0.05, max_j=50):
    """后验降到 threshold 以下，最少要等几个空的时刻。"""
    for j in range(1, max_j + 1):
        if alive_posterior(j, rho, miss) < threshold:
            return j
    return np.inf


class LiveChain:
    """实时版本里的一条"活跃链"：已经确认是母单，继续跟踪它的子单，并判断什么时候结束。"""

    def __init__(self, side, qty, times):
        self.side, self.qty = side, qty
        self.times = list(times)                         # 已经接上的子单时间
        self.dt = np.polyfit(np.arange(len(self.times)), self.times, 1)[0]
        self.misses = 0                                  # 连续几个"该来却没来"的时刻
        self.ended_at = None

    def expected_next(self):
        return self.times[-1] + self.dt * (self.misses + 1)

    def on_trade(self, t, side, qty, tol):
        """来了一笔成交：能接上就接上，返回 True。"""
        if self.ended_at is None and side == self.side and qty == self.qty and abs(t - self.expected_next()) <= tol:
            self.times.append(t)
            self.misses = 0
            self.dt = np.polyfit(np.arange(len(self.times)), self.times, 1)[0]
            return True
        return False

    def on_clock(self, now, tol, rho, miss, threshold=0.05):
        """时间到了 now：数一数又错过了几个该来的时刻，后验低于 threshold 就宣布结束。"""
        while self.ended_at is None and now > self.expected_next() + tol:
            deadline = self.expected_next() + tol
            self.misses += 1
            if alive_posterior(self.misses, rho, miss) < threshold:
                self.ended_at = deadline                 # 在这个时刻宣布结束
        return self.ended_at


def run_live(tape, chain_rows, tol, rho, miss, clock_step=0.1, threshold=0.05):
    """用离线找到的前几笔子单初始化一条活跃链，然后按时间顺序回放后面的成交，返回 (接上的子单时间, 宣布结束的时刻)。"""
    first = tape.loc[chain_rows]
    c = LiveChain(int(first.side.iloc[0]), int(first.qty.iloc[0]), first.t.to_numpy())
    later = tape[tape.t > first.t.iloc[-1]].sort_values("t")
    now = first.t.iloc[-1]
    for r in later.itertuples():
        while now + clock_step < r.t:                    # 成交之间，时钟照样往前走
            now += clock_step
            if c.on_clock(now, tol, rho, miss, threshold) is not None:
                return c.times, c.ended_at
        now = r.t
        c.on_trade(r.t, r.side, r.qty, tol)
    while c.on_clock(now, tol, rho, miss, threshold) is None:
        now += clock_step
    return c.times, c.ended_at


def simulate_end_detection(rho, miss, j_declare, n, rng):
    """模拟 n 张母单，检验"连续 j_declare 个空时刻就宣布结束"这条规则。
    每张母单：第一笔之后，每个时刻以 rho 继续、1 − rho 结束；发出的子单以 miss 的概率没被看到。
    返回 (过早宣布的比例, 正确宣布时平均晚了几个时刻)。过早 = 宣布结束时母单其实还在发单。"""
    early, delays = 0, []
    for _ in range(n):
        empties, slot = 0, 0
        while True:
            slot += 1
            alive = rng.random() < rho
            if not alive:                                # 母单在这个时刻已经结束：之后的时刻全是空的
                delays.append(j_declare - empties)       # 还要再等这么多个空时刻才宣布
                break
            seen = rng.random() >= miss
            empties = 0 if seen else empties + 1
            if empties >= j_declare:                     # 规则触发，但母单其实还活着
                early += 1
                break
    return early / n, float(np.mean(delays)) if delays else np.nan


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    parents = [dict(t0=600, dt=6.5, q=20, m=30, side=1), dict(t0=1500, dt=10.0, q=5, m=25, side=-1)]
    tape = make_tape(3600, 0.3, parents, rng)
    det = detect(tape)
    print(det.drop(columns="rows"))
    print(score(det, tape)[:2])
