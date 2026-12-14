"""太空飞船运货（Jane Street onsite，pandas 数据分析题）：重构的隐藏模型、幸存者偏差分析、5 次实验、最终配置。

重构的隐藏模型（参数按候选人随机，这里取一组和面经数字一致的值，见讲义第 0 节）：
  小行星：次数 ~ Poisson(lam_a)，每次直接撞毁，除非还剩小行星护盾（推进器），每个护盾挡一次。
  太空碎片：次数 ~ Poisson(lam_j)，每次伤害 ~ Normal(mu_j, sd_j)；碎片护盾（力场）免疫全部碎片。
  海盗：次数 ~ Poisson(b * 载货量)（空船不被打），每次伤害 ~ Uniform(p_lo, p_hi) × 0.9^火炮数，
        每次抢走当前货物的 30% 或 70%（各一半概率）。
  伤害直接相加，HP ≤ 0 就沉没；沉没的船什么都不报告。
"""
import numpy as np
import pandas as pd

TRUE = dict(lam_a=0.85, lam_j=1.5, mu_j=34.0, sd_j=8.0, b=0.01, p_lo=20.0, p_hi=100.0, steal=(0.3, 0.7))

# 考场操作清单那一页用的“另一种隐藏规则”：每种都只改一处，用来演示检查点怎么发现、发现后答案怎么变
VARIANTS = {
    "A": (dict(TRUE, b0=1.0), "空船也会遇到海盗（每艘先有平均 1 次，再加 0.01 × 货量）"),
    "B": (dict(TRUE, ast_dmg=40.0), "小行星不是直接撞沉，而是每颗掉 40 血"),
    "C": (dict(TRUE, cannon_f=1.0), "火炮没有用（伤害 ×1）"),
    "D": (dict(TRUE, p_sd=12.0), "海盗伤害不是 20 到 100 均匀，而是均值 60、标准差 12 的正态"),
}


def launch(n, cargo, hp, cannons=0, junk_shield=False, ast_shields=0, par=TRUE, seed=0):
    """发射 n 艘同样配置（或逐艘给定 cargo 数组）的船，返回每艘的完整记录（含沉没的）。"""
    rng = np.random.default_rng(seed)
    cargo = np.broadcast_to(np.asarray(cargo, float), (n,)).copy()
    a = rng.poisson(par["lam_a"], n)
    j = rng.poisson(par["lam_j"], n)
    p = rng.poisson(par.get("b0", 0.0) + par["b"] * cargo)          # b0：空船也会遇到的海盗（默认 0）
    jd = np.zeros(n)
    pdm = np.zeros(n)
    kept = cargo.copy()
    for k in range(1, j.max() + 1 if n else 1):
        m = j >= k
        jd[m] += np.clip(rng.normal(par["mu_j"], par["sd_j"], m.sum()), 0, None)
    for k in range(1, p.max() + 1 if n else 1):
        m = p >= k
        hit = (rng.uniform(par["p_lo"], par["p_hi"], m.sum()) if "p_sd" not in par         # 默认均匀
               else np.clip(rng.normal((par["p_lo"] + par["p_hi"]) / 2, par["p_sd"], m.sum()), 0, None))
        pdm[m] += hit * par.get("cannon_f", 0.9) ** cannons
        kept[m] *= 1 - rng.choice(par["steal"], m.sum())
    if junk_shield:
        jd[:] = 0
    hp_end = hp - jd - pdm
    if par.get("ast_dmg") is None:                                    # 默认：没挡住的小行星直接撞沉
        alive = (a <= ast_shields) & (hp_end > 0)
    else:                                                             # 另一种规则：每颗没挡住的小行星只掉 ast_dmg 血
        hp_end = hp_end - par["ast_dmg"] * np.maximum(a - ast_shields, 0)
        alive = hp_end > 0
    return pd.DataFrame(dict(cargo=cargo, hp=np.round(hp_end, 1), pirates=p, junk=j, asteroids=a,
                             junk_dmg=jd, pirate_dmg=pdm, delivered=np.where(alive, np.floor(kept), 0), alive=alive))


def survivors_csv(seed=1598):
    """第 1 部分的数据：1000 艘、HP 100、载货量 0–200 均匀，只留下回来的船（列和面经一样）。"""
    rng = np.random.default_rng(seed)
    d = launch(1000, rng.integers(0, 201, 1000), 100, seed=seed + 1)
    return d[d.alive][["hp", "cargo", "pirates", "asteroids", "junk"]].reset_index(drop=True), d


def expected_delivery(cargo, hp, cannons, junk_shield, ast_shields, par=TRUE, n=20000, seed=1):
    d = launch(n, cargo, hp, cannons, junk_shield, ast_shields, par, seed)
    return d.delivered.mean(), d.alive.mean()


def best_config(budget=300, base_hp=0, par=TRUE, n=20000, cost=dict(hp=1, cargo=1, cannon=5, junk=100, ast=20),
                hp_step=5, max_cannons=8, max_ast=4):
    """在预算内穷举（火炮数、碎片护盾、小行星护盾、HP），剩下的钱全买货物；用同一组随机数比较（共同随机数）。"""
    rows = []
    for js in (False, True):
        for t in range(max_ast + 1):
            for k in range(max_cannons + 1):
                left = budget - k * cost["cannon"] - js * cost["junk"] - t * cost["ast"]
                for h in range(0, left + 1, hp_step):
                    c = left - h
                    if base_hp + h <= 0 or c < 0:
                        continue
                    e, s = expected_delivery(c, base_hp + h, k, js, t, par, n)
                    rows.append(dict(junk_shield=js, ast=t, cannons=k, hp=base_hp + h, cargo=c, delivered=e, survive=s))
    return pd.DataFrame(rows).sort_values("delivered", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# 第 1 部分：只看到幸存者时的分析
SEED_CSV = 1598                                    # 这个种子恰好回来 212 艘，海盗残差约 60、40、20 多，和面经一致


def junk_per_hit(s):
    """只看“没遇到海盗”的船：每次碎片的伤害 = (100 − HP) / 碎片次数，按碎片次数分组。"""
    t = s[(s.pirates == 0) & (s.junk > 0)].assign(per_hit=lambda d: (100 - d.hp) / d.junk)
    return t.groupby("junk").per_hit.agg(["mean", "count"])


def pirate_residual(s, mu_j):
    """遇到过海盗的船：扣掉估计的碎片伤害，平均到每次海盗。"""
    t = s[s.pirates > 0].assign(per_pirate=lambda d: (100 - d.hp - mu_j * d.junk) / d.pirates)
    return t.groupby("junk").per_pirate.agg(["mean", "count"])


def survival_by_cargo(full, bins=(0, 50, 100, 150, 200)):
    """发射时载货量是 0–200 均匀的，所以每个区间大约发了 1000 × 宽度/201 艘；回来的除以发出的就是生还率。"""
    g = full.groupby(pd.cut(full.cargo, bins, include_lowest=True), observed=True)
    return pd.DataFrame(dict(launched=g.size(), back=g.alive.sum(), rate=g.alive.mean(),
                             pirates_survivors=full[full.alive].groupby(pd.cut(full[full.alive].cargo, bins,
                                                                                 include_lowest=True), observed=True).pirates.mean()))


def q_survive_given_k(par, kmax=4, n=200000, seed=3):
    """给定遇到 k 次海盗，HP 100 的船（没有小行星）活下来的概率 q_k：用估计的伤害模型模拟。"""
    rng = np.random.default_rng(seed)
    j = rng.poisson(par["lam_j"], n)
    jd = np.array([rng.normal(par["mu_j"], par["sd_j"], m).clip(0).sum() for m in j])
    out = []
    for k in range(kmax + 1):
        pdm = rng.uniform(par["p_lo"], par["p_hi"], (n, k)).sum(1) if k else 0
        out.append(float(np.mean(jd + pdm < 100)))
    return np.array(out)


def fit_pirate_rate(s, q):
    """幸存者里海盗次数的条件分布：P(k | 活着, c) ∝ Poisson(k; b·c) · q_k。对 b 做极大似然（网格）。"""
    from scipy.stats import poisson
    bs = np.linspace(0.001, 0.03, 300)
    k = s.pirates.clip(upper=len(q) - 1).to_numpy()
    c = s.cargo.to_numpy()
    ll = []
    for b in bs:
        lam = b * c
        pk = poisson.pmf(np.arange(len(q))[None, :], lam[:, None]) * q[None, :]
        ll.append(np.sum(np.log(pk[np.arange(len(k)), k] / pk.sum(1))))
    naive = s.pirates.sum() / s.cargo.sum()        # 不管生还偏差：海盗总次数 / 总载货量
    return bs[int(np.argmax(ll))], naive


# ---------------------------------------------------------------------------------------------
# 英文简化版：海盗 20 伤害 20%，小行星 100 伤害 3%，碎片 32 伤害 10%；300 点分给货物、HP、道具
SIMPLE = dict(pirate=(20, 0.20), asteroid=(100, 0.03), junk=(32, 0.10))


def simple_survival(hp, cannons, thrusters, forcefield, cannon_all=False, poisson=False, kmax=6):
    """每种威胁每趟出现与否独立（poisson=True 时出现次数是 Poisson，均值就是给的百分比）。活着要求总伤害 < HP。"""
    from itertools import product
    from scipy.stats import poisson as pois
    f = 0.9 ** cannons
    dist = {}
    for name, (dmg, p) in SIMPLE.items():
        ks = range(kmax + 1) if poisson else (0, 1)
        pk = [pois.pmf(k, p) for k in ks] if poisson else [1 - p, p]
        dist[name] = list(zip(ks, pk))
    tot = 0.0
    for (kp, pp), (ka, pa), (kj, pj) in product(dist["pirate"], dist["asteroid"], dist["junk"]):
        dmg = kp * 20 * f + max(0, ka - thrusters) * 100 * (f if cannon_all else 1) + (0 if forcefield else kj * 32 * (f if cannon_all else 1))
        tot += pp * pa * pj * (dmg < hp)
    return tot


def simple_best(budget=300, **kw):
    rows = []
    for ff in (0, 1):
        for t in range(0, 3):
            for k in range(0, 9):
                left = budget - 100 * ff - 20 * t - 5 * k
                for hp in range(1, left + 1):
                    s = simple_survival(hp, k, t, ff, **kw)
                    rows.append(dict(forcefield=ff, thrusters=t, cannons=k, hp=hp, cargo=left - hp, survive=s,
                                     expected=(left - hp) * s))
    return pd.DataFrame(rows).sort_values("expected", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# 正式版：5 次实验（每次 10000 艘同配置）。沉没的船什么都不报告，回来的船报告题目允许的列
PLAN = {   # 名字: (配置, 目的)
    "E1": (dict(cargo=0, hp=200, ast_shields=5), "空船、厚血、5 个推进器：几乎全部回来，没有幸存者偏差。数碎片和小行星、量碎片伤害、看空船招不招海盗"),
    "E2": (dict(cargo=100, hp=200), "100 货、厚血、不带推进器：海盗频率、海盗伤害的分布、抢货比例；生还率核对小行星是不是一撞就沉"),
    "E3": (dict(cargo=50, hp=250), "50 货、更厚的血：海盗频率是不是和货量成正比（和 E1 的 0、E2 的 100 连成一条过原点的线）"),
    "E4": (dict(cargo=100, hp=180, cannons=4), "同 E2 但 4 门炮：火炮是不是每门 ×0.9"),
    "E5": (None, "按前四次估计出的最优配置试跑：生还率和送达量是否和模型预测一致"),
}


def q_given_k(hp, dmg, kmax=6, cannons=0, n=200000, seed=4):
    """HP 为 hp、不带推进器时，遇到 k 次海盗还能活（只看伤害）的概率。dmg 是估出来的伤害参数。"""
    rng = np.random.default_rng(seed)
    m = rng.poisson(dmg["lam_j"], n)
    jd = np.zeros(n)
    for i in range(1, m.max() + 1):
        jd[m >= i] += rng.normal(dmg["mu_j"], dmg["sd_j"], (m >= i).sum()).clip(0)
    pdm = np.cumsum(rng.uniform(dmg["p_lo"], dmg["p_hi"], (n, kmax)) * 0.9 ** cannons, axis=1)
    return np.array([np.mean(jd < hp)] + [np.mean(jd + pdm[:, k - 1] < hp) for k in range(1, kmax + 1)])


def fit_trial_lambda(k, q, lam_max=5.0):
    """同一配置的一批船：回来的船里海盗次数 ∝ Poisson(k; λ) · q_k，对平均次数 λ 做极大似然（不假设和货量成正比）。"""
    from scipy.stats import poisson
    cnt = np.bincount(np.clip(np.asarray(k), 0, len(q) - 1), minlength=len(q))
    lam = np.linspace(0.0, lam_max, 2001)[1:]
    pk = poisson.pmf(np.arange(len(q))[None, :], lam[:, None]) * q[None, :]
    ll = (np.log(np.clip(pk / pk.sum(1, keepdims=True), 1e-300, None)) * cnt[None, :]).sum(1)
    return float(lam[np.argmax(ll)])


def fit_trial_rate(k, cargo, q):
    """同一货量的一批船：回来的船里海盗次数的分布 ∝ Poisson(k; b·cargo) · q_k，对 b 做极大似然。"""
    from scipy.stats import poisson
    k = np.clip(np.asarray(k), 0, len(q) - 1)
    cnt = np.bincount(k, minlength=len(q))
    bs = np.linspace(0.002, 0.03, 561)
    pk = poisson.pmf(np.arange(len(q))[None, :], bs[:, None] * cargo) * q[None, :]
    ll = (np.log(pk / pk.sum(1, keepdims=True)) * cnt[None, :]).sum(1)
    return float(bs[np.argmax(ll)])


def fit_pooled_rate(trials, dmg, kmax=6):
    """几次试发一起估海盗频率：trials 是 [(回来的船, 货量, HP, 火炮数), ...]，似然相加。"""
    from scipy.stats import poisson
    bs = np.linspace(0.002, 0.03, 561)
    ll = np.zeros_like(bs)
    for e, cargo, hp, cannons in trials:
        q = q_given_k(hp, dmg, kmax, cannons)
        cnt = np.bincount(np.clip(e.pirates, 0, kmax), minlength=kmax + 1)
        pk = poisson.pmf(np.arange(kmax + 1)[None, :], bs[:, None] * cargo) * q[None, :]
        ll += (np.log(pk / pk.sum(1, keepdims=True)) * cnt[None, :]).sum(1)
    return float(bs[np.argmax(ll)])


def observe(cfg, par=TRUE, n=10000, seed=0):
    """只返回回来的船，列是题目允许看到的：剩余 HP、送到的货、海盗次数；
    带了推进器才有 asteroids（用掉的推进器数），没买力场才有 junk。"""
    d = launch(n, cfg.get("cargo", 0), cfg["hp"], cfg.get("cannons", 0), cfg.get("junk_shield", False),
               cfg.get("ast_shields", 0), par, seed)
    d = d[d.alive]
    out = pd.DataFrame(dict(hp=d.hp, cargo=d.delivered.astype(int), pirates=d.pirates))
    if cfg.get("ast_shields", 0):
        out["asteroids"] = d.asteroids
    if not cfg.get("junk_shield", False):
        out["junk"] = d.junk
    return out.reset_index(drop=True)


def estimate(e1, e2, e3, e4, n=10000):
    """从前四次实验估计全部参数（就是考场上让面试官跑的那几行 pandas）。"""
    c1, c2, c3, c4 = (PLAN[k][0] for k in ("E1", "E2", "E3", "E4"))
    lam_a = e1.asteroids.mean()                           # E1 几乎全部回来，直接平均就是频率
    lam_j = e1.junk.mean()
    loss1 = c1["hp"] - e1.hp                              # E1 没有海盗，掉的血全是碎片
    mu_j = (loss1 * e1.junk).sum() / (e1.junk ** 2).sum()  # 过原点回归：掉血 ≈ μ × 次数
    resid = loss1 - mu_j * e1.junk
    sd_j = np.sqrt((resid ** 2)[e1.junk > 0].sum() / e1.junk[e1.junk > 0].sum())
    one = e2[(e2.pirates == 1) & (e2.junk == 0)]          # 只遇到 1 次海盗、没有碎片：掉的血就是这一次海盗
    pir = c2["hp"] - one.hp
    dmg = dict(lam_j=lam_j, mu_j=mu_j, sd_j=sd_j, p_lo=float(pir.min()), p_hi=float(pir.max()))
    b2_naive = e2.pirates.mean() / c2["cargo"]            # 直接平均：遇到 3 次海盗的船会被打沉，偏低
    b3_naive = e3.pirates.mean() / c3["cargo"]
    b2 = fit_trial_rate(e2.pirates, c2["cargo"], q_given_k(c2["hp"], dmg))
    b3 = fit_trial_rate(e3.pirates, c3["cargo"], q_given_k(c3["hp"], dmg))
    kept = one.cargo / c2["cargo"]                        # 留下的比例：0.3 或 0.7
    one4 = e4[(e4.pirates == 1) & (e4.junk == 0)]
    pir4 = c4["hp"] - one4.hp
    surv2 = len(e2) / n
    return dict(lam_a=lam_a, lam_j=lam_j, mu_j=mu_j, sd_j=sd_j, b=(b2 + b3) / 2, b2=b2, b3=b3,
                b2_naive=b2_naive, b3_naive=b3_naive,
                p_lo=float(pir.min()), p_hi=float(pir.max()), pir_mean=float(pir.mean()),
                kept_values=sorted(kept.round(1).unique().tolist()), kept_share_high=float((kept > 0.5).mean()),
                cannon_factor_4=float(pir4.mean() / pir.mean()), surv2=surv2, p_no_ast=float(np.exp(-lam_a)),
                pirates_empty=float(e1.pirates.mean()), surv1=len(e1) / n)

def asteroid_rate_from_survival(rate, par, n=400000, seed=12):
    """CSV 里 asteroids 全是 0：撞上就沉，看不到。只能从总生还率倒推：
    生还率 = P(没有小行星) × P(伤害扛得住)，P(没有小行星) = exp(−λ_a)。"""
    rng = np.random.default_rng(seed)
    p_ok = launch(n, rng.integers(0, 201, n), 100, ast_shields=99, par=par, seed=seed + 1).alive.mean()
    return float(-np.log(rate / p_ok)), float(p_ok)


def simple_sensitivity(name, probs, budget=300):
    """英文简化版：把某一种威胁的概率换成 probs 里的每个值，看最优配置变不变。
    返回 [(概率, 最优配置的一行)]。"""
    old = SIMPLE[name]
    out = []
    try:
        for p in probs:
            SIMPLE[name] = (old[0], p)
            out.append((p, simple_best(budget).iloc[0].to_dict()))
    finally:
        SIMPLE[name] = old
    return out


def wilson(k, n, z=1.96):
    """k 次 / n 艘的 95% Wilson 区间。"""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return c - h, c + h


# ---------- 拓展 ----------

def q_survive_given_m(par, mmax=4, n=200000, seed=5):
    """拓展 1：给定遇到 m 次碎片，HP 100、货量 0–200 均匀的船（只看伤害）活下来的概率。
    海盗次数是 Poisson(b × 货量)，每次伤害 U(p_lo, p_hi)。"""
    rng = np.random.default_rng(seed)
    cargo = rng.uniform(0, 200, n)
    k = rng.poisson(par["b"] * cargo)
    pdm = np.zeros(n)
    for i in range(1, k.max() + 1):
        pdm[k >= i] += rng.uniform(par["p_lo"], par["p_hi"], (k >= i).sum())
    out = []
    for m in range(mmax + 1):
        jd = rng.normal(par["mu_j"], par["sd_j"], (n, m)).clip(0).sum(1) if m else 0
        out.append(float(np.mean(jd + pdm < 100)))
    return np.array(out)


def fit_junk_rate(m, q):
    """回来的船里碎片次数 ∝ Poisson(m; λ) · q_m，对 λ 做极大似然（网格）。"""
    from scipy.stats import poisson
    cnt = np.bincount(np.clip(np.asarray(m), 0, len(q) - 1), minlength=len(q))
    lam = np.linspace(0.05, 4.0, 3951)
    pk = poisson.pmf(np.arange(len(q))[None, :], lam[:, None]) * q[None, :]
    ll = (np.log(pk / pk.sum(1, keepdims=True)) * cnt[None, :]).sum(1)
    return float(lam[np.argmax(ll)]), lam, ll
