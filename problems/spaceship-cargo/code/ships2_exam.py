# 考场版（第 2 部分）：5 次试发 → 估参数 → 模拟选配置 → 试跑对账。send() 在面试环境里是现成的接口，这里用重构的模拟器代替
import numpy as np
import pandas as pd
from ships import TRUE, observe

N = 10000
SEEDS = {(0, 200, 0, 5, False): 1, (100, 200, 0, 0, False): 2, (50, 250, 0, 0, False): 3, (100, 180, 4, 0, False): 4}


def send(cargo=0, hp=0, cannons=0, thrusters=0, forcefield=False, rules=TRUE):   # 货、HP 各 1，炮 5，推进器 20，力场 100
    assert cargo + hp + 5 * cannons + 20 * thrusters + 100 * forcefield <= 300
    key = (cargo, hp, cannons, thrusters, forcefield)                         # 和第二页用同一批随机数
    cfg = dict(cargo=cargo, hp=hp, cannons=cannons, ast_shields=thrusters, junk_shield=forcefield)
    return observe(cfg, rules, seed=SEEDS.get(key, 1000 + 7 * cargo + 3 * hp + 11 * cannons + 13 * thrusters))


# E1 空船、厚血、5 个推进器：几乎全部回来，没有幸存者偏差
e1 = send(hp=200, thrusters=5)
lam_a, lam_j = e1.asteroids.mean(), e1.junk.mean()                      # 小行星、碎片的频率
mu_j = ((200 - e1.hp) * e1.junk).sum() / (e1.junk ** 2).sum()           # 每次碎片的伤害（过原点回归）
sd_j = (200 - e1.hp)[e1.junk == 1].std()

# E2 100 货、厚血、不带推进器：海盗
e2 = send(cargo=100, hp=200)
one = e2[(e2.pirates == 1) & (e2.junk == 0)]                            # 只挨了一次海盗
p_lo, p_hi = (200 - one.hp).min(), (200 - one.hp).max()

# E3 50 货：海盗次数和货量成正比吗；E4 四门炮：每门 ×0.9 吗
e3 = send(cargo=50, hp=250)
e4 = send(cargo=100, hp=180, cannons=4)
one4 = e4[(e4.pirates == 1) & (e4.junk == 0)]
b = e3.pirates.mean() / 50                    # E3 血最厚、货最少，偏差最小；E5 之后再校准
print(f"E1 回来 {len(e1) / N:.3f}  海盗 {e1.pirates.sum()}  小行星 {lam_a:.3f}  碎片 {lam_j:.3f} 次 × {mu_j:.1f}（sd {sd_j:.1f}）")
print(f"E2 回来 {len(e2) / N:.3f}（无小行星概率 {np.exp(-lam_a):.3f}）  海盗伤害 {p_lo:.1f}–{p_hi:.1f}  送到 {sorted(one.cargo.unique().tolist())}")
print(f"海盗/货：E2 {e2.pirates.mean() / 100:.4f}  E3 {b:.4f}   炮 4 门系数 {(180 - one4.hp).mean() / (200 - one.hp).mean():.3f}")


def sim(cargo, hp, cannons, thrusters, b=b, n=20000, seed=0):
    r = np.random.default_rng(seed)                                     # 每个配置用同一个种子：比较更稳
    K = np.arange(8)
    jm = r.poisson(lam_j, n)[:, None] > K                               # 第 i 次碎片发生了没有
    pm = r.poisson(b * cargo, n)[:, None] > K                           # 第 i 次海盗发生了没有
    dmg = (r.normal(mu_j, sd_j, (n, 8)) * jm).sum(1) + (r.uniform(p_lo, p_hi, (n, 8)) * pm).sum(1) * 0.9 ** cannons
    keep = np.where(pm, r.choice([0.3, 0.7], (n, 8)), 1.0).prod(1)      # 每次海盗留下 30% 或 70%
    alive = (r.poisson(lam_a, n) <= thrusters) & (dmg < hp)
    return float((alive * np.floor(cargo * keep)).mean()), float(alive.mean())   # 每艘平均送到的货、生还率


def search(b):
    rows = [dict(t=t, c=c, hp=h, cargo=300 - 20 * t - 5 * c - h, v=sim(300 - 20 * t - 5 * c - h, h, c, t, b)[0])
            for t in (1, 2, 3) for c in range(7) for h in range(100, 201, 5)]
    return pd.DataFrame(rows).sort_values("v", ascending=False).reset_index(drop=True)


grid = search(b)
best = grid.iloc[0]
print(grid.head(3).round(2).to_string(index=False))

# E5 试跑最优配置，和模型对账；生还率对不上就用它反推海盗频率，再搜一次
cfg = dict(cargo=int(best.cargo), hp=int(best.hp), cannons=int(best.c), thrusters=int(best.t))
e5 = send(**cfg)
pred_v, pred_s = sim(cfg["cargo"], cfg["hp"], cfg["cannons"], cfg["thrusters"], b)
print(f"E5 生还 {len(e5) / N:.3f}（预测 {pred_s:.3f}）  每艘送到 {e5.cargo.sum() / N:.2f}（预测 {pred_v:.2f}）")
b5 = min(np.arange(0.0080, 0.0141, 0.0002),
         key=lambda x: abs(sim(cfg["cargo"], cfg["hp"], cfg["cannons"], cfg["thrusters"], x)[1] - len(e5) / N))
final = search(b5).iloc[0]
print(f"校准后海盗频率 {b5:.4f}；最终配置：{int(final.t)} 个推进器、{int(final.c)} 门炮、HP {int(final.hp)}、货 {int(final.cargo)}，每艘约 {final.v:.1f}")
