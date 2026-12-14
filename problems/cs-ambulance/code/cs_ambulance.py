"""第 334 题（citsec onsite）：纽约急救车调度的案例题。

面经没有给数据，这里造一个“模拟城市”重现题目的结构：5 个区、25 个片区、一周的呼叫，
每个呼叫有时间、片区、危急程度；急救车从固定的站点出发，送医院、交接后回站。
所有数字都是模拟的，只用来演示分析方法。
"""
import heapq
import numpy as np
import pandas as pd

BOROUGHS = {  # 区：中心坐标（公里）、片区数、每个片区每天的基础呼叫数、计划里分到的车（按人口而不是按需求）
    "Manhattan": ((0, 0), 5, 28, 12),
    "Bronx": ((3, 9), 5, 31, 10),
    "Brooklyn": ((1, -9), 6, 22, 15),
    "Queens": ((10, -2), 6, 16, 14),
    "Staten Island": ((-11, -14), 3, 9, 4),
}
SEV_P = {"Bronx": [0.28, 0.37, 0.35]}          # Bronx 的危急呼叫比例更高；其余区用下面的默认
SEV_DEFAULT = [0.18, 0.37, 0.45]
TRANSPORT_P = [0.95, 0.75, 0.35]               # 危急程度 1、2、3 需要送医院的概率
HOSPITALS = np.array([(0.5, 1.0), (2.5, 8.0), (0.0, -8.0), (9.0, -1.0), (-10.0, -13.0), (4.0, -5.0)])
TARGET = 8.0                                   # 危急呼叫的目标响应时间（分钟）


def hour_profile(borough="Brooklyn"):
    """一天 24 小时的需求形状（平均为 1）：凌晨最低。Manhattan 白天人多，高峰在 13 点；其余区是住宅区，高峰在傍晚 18 点。"""
    h = np.arange(24)
    c = 13 if borough == "Manhattan" else 18
    f = 0.5 + 0.75 * np.exp(-0.5 * ((h - c) / 4.0) ** 2)
    return f / f.mean()


DAY_F = np.array([1.06, 1.0, 0.99, 1.0, 1.03, 0.98, 0.94])       # 周一到周日


def city(seed=0):
    """片区表：编号、区、坐标、每天基础呼叫数、危急比例。"""
    rng = np.random.default_rng(seed)
    rows = []
    for b, ((cx, cy), n, base, _) in BOROUGHS.items():
        for k in range(n):
            ang = 2 * np.pi * k / n + rng.uniform(-0.3, 0.3)
            r = rng.uniform(1.2, 3.2) if b != "Staten Island" else rng.uniform(2, 4.5)
            rows.append(dict(zone=len(rows), borough=b, x=cx + r * np.cos(ang), y=cy + r * np.sin(ang),
                             rate=base * rng.uniform(0.7, 1.3), sev=SEV_P.get(b, SEV_DEFAULT)))
    return pd.DataFrame(rows)


def base_fleet(Z):
    """现行部署：每个区的车按计划数平均分到区内各片区的站点（站点 = 片区中心）。"""
    home = []
    for b, (_, n, _, cars) in BOROUGHS.items():
        zs = Z.zone[Z.borough == b].to_list()
        for i in range(cars):
            home.append(zs[i % len(zs)])
    return home


def travel_min(d_km, hour, rng=None):
    """行驶时间（分钟）：街道距离 ≈ 直线 × 1.3；车速白天高峰 20 公里/时、夜里 32；有随机波动（对数正态）。"""
    speed = 32 - 12 * np.exp(-0.5 * ((hour - 15) / 4) ** 2)
    t = 1.3 * d_km / speed * 60 + 1.5                         # 1.5 分钟出车准备
    if rng is not None:
        t = t * rng.lognormal(-0.045, 0.3)
    return t


def handoff_min(hour):
    """医院交接时间：基础 18 分钟，下午到晚上急诊拥挤时最多再加 22 分钟。"""
    return 18 + 22 * np.exp(-0.5 * ((hour - 18) / 3.5) ** 2)


def calls(Z, seed=1, days=7):
    """一周的呼叫：每个片区每小时是泊松到达，强度 = 基础 × 小时形状 × 星期系数（周五、周六深夜再加 25%）。
    呼叫地点 = 片区中心 + 各方向标准差 0.8 公里的随机偏移。"""
    rng = np.random.default_rng(seed)
    hp = {b: hour_profile(b) for b in BOROUGHS}
    out = []
    for d in range(days):
        for h in range(24):
            night = 1.25 if (d in (4, 5) and h >= 22) or (d in (5, 6) and h <= 2) else 1.0
            for z in Z.itertuples():
                n = rng.poisson(z.rate / 24 * hp[z.borough][h] * DAY_F[d] * night)
                for _ in range(n):
                    t = d * 1440 + h * 60 + rng.uniform(0, 60)
                    out.append((t, z.zone, z.borough, rng.choice(3, p=z.sev) + 1,
                                z.x + rng.normal(0, 0.8), z.y + rng.normal(0, 0.8)))
    C = pd.DataFrame(out, columns=["t", "zone", "borough", "sev", "x", "y"]).sort_values("t").reset_index(drop=True)
    C["day"] = (C.t // 1440).astype(int); C["hour"] = ((C.t % 1440) // 60).astype(int)
    return C


def simulate(Z, C, home, seed=2, plan=None, move_cost=20.0, days=7, handoff_extra=0.0, priority=True):
    """离散事件模拟。派车规则：最近的空闲车；没有空闲车时排队，危急程度高的先派、同级先来先派。
    一次任务 = 出车 + 现场 12–20 分钟 + （需要时）送最近的医院 + 交接 + 回站。
    plan = {换班的分钟（一天里）: 新的站点表}：到点时，站点变了的空闲车开过去，路上 move_cost 分钟不能接单；
    正在忙的车做完后回新站点。
    handoff_extra：每次交接额外多出的分钟（医院拥挤的情景）；priority=False 时排队按先来先派，不看危急程度。
    返回每个呼叫的等待（排队）时间、行驶时间、响应时间、派出的车；以及每辆车的忙碌区间（含调动）。"""
    rng = np.random.default_rng(seed)
    XY = Z[["x", "y"]].to_numpy()
    home = list(home)
    N = len(home)
    free_at = np.zeros(N)                 # 每辆车回到站点、重新可用的时刻
    pos = np.array([XY[h] for h in home])
    wait = np.zeros(len(C)); trav = np.zeros(len(C)); unit = np.zeros(len(C), int)
    queue, busy = [], []                   # 排队的呼叫；(开始, 结束, 车) 的忙碌记录
    T = C.t.to_numpy(); SV = C.sev.to_numpy(); CXY = C[["x", "y"]].to_numpy()
    events = [(T[i], 0, i) for i in range(len(C))]           # (时刻, 类型 0=呼叫 1=车回站 2=换班, 编号)
    for d in range(days):
        for m in (plan or {}):
            events.append((d * 1440 + m, 2, m))
    heapq.heapify(events)

    def dispatch(i, now, j):
        hr = (now % 1440) / 60
        d = np.hypot(*(pos[j] - CXY[i]))
        tt = travel_min(d, hr, rng)
        scene = rng.uniform(12, 20)
        end = now + tt + scene
        if rng.random() < TRANSPORT_P[SV[i] - 1]:
            hd = np.hypot(*(HOSPITALS - CXY[i]).T)
            hsp = HOSPITALS[hd.argmin()]
            end += travel_min(hd.min(), hr, rng) + (handoff_min(((end % 1440) / 60)) + handoff_extra) * rng.lognormal(-0.02, 0.2)
            back = np.hypot(*(hsp - XY[home[j]]))
        else:
            back = np.hypot(*(CXY[i] - XY[home[j]]))
        end += travel_min(back, hr, rng)
        pos[j] = XY[home[j]]
        free_at[j] = end
        wait[i] = now - T[i]; trav[i] = tt; unit[i] = j
        busy.append((now, end, j))
        heapq.heappush(events, (end, 1, j))

    avail = np.ones(N, bool)
    while events:
        now, kind, k = heapq.heappop(events)
        if kind == 2:                                         # 换班：空闲且站点变了的车开去新站点
            new = plan[k]
            for j in range(N):
                if new[j] != home[j]:
                    home[j] = new[j]
                    if avail[j]:
                        avail[j] = False
                        pos[j] = XY[home[j]]
                        busy.append((now, now + move_cost, j))
                        heapq.heappush(events, (now + move_cost, 1, j))
            continue
        if kind == 0:
            idle = np.where(avail)[0]
            if len(idle):
                d = np.hypot(*(pos[idle] - CXY[k]).T)
                j = idle[d.argmin()]
                avail[j] = False
                dispatch(k, now, j)
            else:
                heapq.heappush(queue, (SV[k] if priority else 0, T[k], k))
        else:
            if queue:
                _, _, i = heapq.heappop(queue)
                dispatch(i, now, k)
            else:
                avail[k] = True
    out = C.copy()
    out["wait"] = wait; out["travel"] = trav; out["resp"] = wait + trav; out["unit"] = unit
    return out, pd.DataFrame(busy, columns=["start", "end", "unit"])


def utilization(busy, N, days=7):
    """每小时平均有多少比例的车在忙（按分钟积分）。返回 7×24 的数组。"""
    grid = np.zeros(days * 1440)
    for s, e in zip(busy.start.to_numpy(), busy.end.to_numpy()):
        a, b = int(s), min(int(e), days * 1440)
        grid[a:b] += 1
    return grid.reshape(days, 24, 60).mean(2) / N


def erlang_c(lam, mu, n):
    """M/M/n 排队：来了要等的概率（Erlang C）和平均等待时间。lam、mu 单位一致。"""
    a = lam / mu
    if a >= n:
        return 1.0, np.inf
    s, term = 1.0, 1.0
    for k in range(1, n):
        term *= a / k
        s += term
    term *= a / n
    pc = term * n / (n - a) / (s + term * n / (n - a))
    return pc, pc / (n * mu - lam)


def coverage_matrix(Z, hour=15, target=TARGET):
    """片区 i 能否被站点 j 在目标时间内到达（用这个小时的平均车速）。"""
    XY = Z[["x", "y"]].to_numpy()
    d = np.hypot(XY[:, None, 0] - XY[None, :, 0], XY[:, None, 1] - XY[None, :, 1])
    return travel_min(d, hour) <= target


def mexclp_gain(Z, home, q, cover, weight):
    """MEXCLP（Daskin 1983）的边际收益：在站点 j 再加一辆车，期望被覆盖的加权需求增加多少。
    片区 i 已有 k_i 辆车能及时到达，每辆车忙的概率是 q：至少一辆空闲的概率 1 − q^k。
    多一辆车：增加 q^{k_i}(1 − q)。"""
    k = np.array([sum(cover[i, h] for h in home) for i in range(len(Z))])
    return np.array([(weight * cover[:, j] * q**k * (1 - q)).sum() for j in range(len(Z))]), k


def greedy_add(Z, home, n_add, q, cover, weight):
    """一辆一辆地加：每次加到边际收益最大的站点。"""
    home = list(home); picks = []
    for _ in range(n_add):
        g, _ = mexclp_gain(Z, home, q, cover, weight)
        j = int(g.argmax()); picks.append((j, g[j])); home.append(j)
    return picks


def metrics(S):
    s1 = S[S.sev == 1]
    return dict(危急8分钟内=(s1.resp <= TARGET).mean(), 危急平均=s1.resp.mean(), 全部平均=S.resp.mean(),
                全部P90=S.resp.quantile(0.9), 排队比例=(S.wait > 0.01).mean())


SEV_W = np.array([1.0, 0.5, 0.2])              # 危急程度 1、2、3 的权重


def zone_weight(Z, hours):
    """片区在这些小时里的“加权需求”：每小时期望呼叫数 × 危急程度权重的平均。"""
    w = []
    for z in Z.itertuples():
        hp = hour_profile(z.borough)[list(hours)].mean()
        w.append(z.rate / 24 * hp * float(np.dot(z.sev, SEV_W)))
    return np.array(w)


def rebalance(Z, home, q, cover, weight, H, move_cost=20.0, max_moves=8):
    """调动：每次找“搬走损失最小的车”和“加进去收益最大的站点”，
    只有当 收益 × (H − 搬运时间) > 损失 × H 时才搬（搬运途中两边都覆盖不到）。H 是新部署要维持的小时数。"""
    home = list(home); moves = []
    m = move_cost / 60
    for _ in range(max_moves):
        k = np.array([sum(cover[i, h] for h in home) for i in range(len(Z))])
        loss = np.array([(weight * cover[:, j] * q ** (k - 1) * (1 - q)).sum() for j in range(len(Z))])
        gain = np.array([(weight * cover[:, j] * q ** k * (1 - q)).sum() for j in range(len(Z))])
        src = min(set(home), key=lambda j: loss[j])
        dst = int(np.argmax(gain - 1e9 * (np.arange(len(Z)) == src)))
        if gain[dst] * (H - m) <= loss[src] * H:
            break
        home[home.index(src)] = dst
        moves.append((src, dst, gain[dst], loss[src]))
    return home, moves


def move_threshold(H, move_cost=20.0):
    """搬一辆车值得的条件：收益 × (H − 搬运时间) > 损失 × H，即 收益/损失 > H / (H − 搬运时间)。H 单位小时。"""
    m = move_cost / 60
    return np.where(H > m, H / np.maximum(H - m, 1e-9), np.inf)


def little_check(S, B, N, days=7):
    """按一天里的小时：到达率 λ（每分钟）、平均任务时长 E[S]（分钟）、Little 公式预测的忙碌车数 λE[S]、实际平均忙碌车数。"""
    lam = S.groupby("hour").size() / (days * 60)
    dur = (B.end - B.start).mean()
    U = utilization(B, N, days)
    return pd.DataFrame({"lam": lam, "pred_busy": lam * dur, "obs_busy": U.mean(0) * N, "dur": dur})


def mexclp_value(Z, home, q, cover, weight):
    """MEXCLP 的目标值：Σ_i 加权需求_i × (1 − q^{k_i})。"""
    k = np.array([sum(cover[i, h] for h in home) for i in range(len(Z))])
    return float((weight * (1 - q ** k)).sum())


def mgn_sim(load, mean=60.0, n=55, cv=0.5, customers=200_000, seed=0):
    """M/G/n 先来先服务的排队模拟：泊松到达（负载 = 到达率 × 平均任务时长），任务时长对数正态、变异系数 cv。
    返回（来了要等的比例, 平均等待）。"""
    rng = np.random.default_rng(seed)
    lam = load / mean
    arr = np.cumsum(rng.exponential(1 / lam, customers))
    s2 = np.log(1 + cv ** 2)
    svc = rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), customers)
    free = [0.0] * n
    heapq.heapify(free)
    waits = np.empty(customers)
    for i in range(customers):
        f = heapq.heappop(free)
        start = max(arr[i], f)
        waits[i] = start - arr[i]
        heapq.heappush(free, start + svc[i])
    w = waits[customers // 10:]
    return float((w > 1e-9).mean()), float(w.mean())


def coverage_prob(Z, hour=18, target=TARGET, prob=0.9, sigma=0.3):
    """随机行驶时间下的覆盖：P(行驶时间 ≤ 目标) ≥ prob 才算覆盖。行驶时间 = 平均 × 对数正态(−σ²/2, σ)。"""
    from scipy.stats import norm
    XY = Z[["x", "y"]].to_numpy()
    d = np.hypot(XY[:, None, 0] - XY[None, :, 0], XY[:, None, 1] - XY[None, :, 1])
    m = travel_min(d, hour) - 1.5
    p = norm.cdf((np.log(np.maximum(target - 1.5, 1e-9) / np.maximum(m, 1e-9)) + sigma ** 2 / 2) / sigma)
    return p >= prob


def milp_add(Z, home, n_add, q, cover, weight, kmax=8):
    """把 MEXCLP 线性化以后用整数规划求"再加 n_add 辆车放哪"：
    变量 n_j（站点 j 新加几辆，整数）、y_ik（片区 i 至少被 k 辆车覆盖，0/1）；
    目标 max Σ_i w_i Σ_k (1 − q) q^{k−1} y_ik；约束 Σ_k y_ik ≤ 现有覆盖数_i + Σ_j a_ij n_j，Σ_j n_j = n_add。"""
    from scipy.optimize import milp, LinearConstraint, Bounds
    nz = len(Z)
    k0 = np.array([sum(cover[i, h] for h in home) for i in range(nz)])
    nv = nz + nz * kmax
    c = np.zeros(nv)
    for i in range(nz):
        for k in range(1, kmax + 1):
            c[nz + i * kmax + k - 1] = -weight[i] * (1 - q) * q ** (k - 1)
    A_rows, lo, hi = [], [], []
    for i in range(nz):
        row = np.zeros(nv)
        row[nz + i * kmax: nz + (i + 1) * kmax] = 1
        row[:nz] = -cover[i, :].astype(float)
        A_rows.append(row); lo.append(-np.inf); hi.append(k0[i])
    row = np.zeros(nv); row[:nz] = 1
    A_rows.append(row); lo.append(n_add); hi.append(n_add)
    res = milp(c, constraints=LinearConstraint(np.array(A_rows), lo, hi), integrality=np.ones(nv),
               bounds=Bounds(np.zeros(nv), np.r_[np.full(nz, n_add), np.ones(nz * kmax)]))
    n = np.round(res.x[:nz]).astype(int)
    return [j for j in range(nz) for _ in range(n[j])], -res.fun
