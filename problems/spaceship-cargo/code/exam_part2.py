# 考场版（第 2 部分）：5 次试发 → 估参数 → 模拟选配置。send() 在面试环境里是现成的接口，这里用重构的模拟器代替
import numpy as np
import pandas as pd
from ships import observe

N = 10000


def send(cargo=0, hp=0, cannons=0, thrusters=0, forcefield=False):     # 每艘预算 300：货、HP 各 1，炮 5，推进器 20，力场 100
    assert cargo + hp + 5 * cannons + 20 * thrusters + 100 * forcefield <= 300
    return observe(dict(cargo=cargo, hp=hp, cannons=cannons, ast_shields=thrusters, junk_shield=forcefield), seed=cargo + hp + cannons)


# E1 空船、厚血、5 个推进器：几乎全部回来，没有幸存者偏差
e1 = send(hp=200, thrusters=5)
lam_a, lam_j = e1.asteroids.mean(), e1.junk.mean()                      # 小行星、碎片的频率
mu_j = ((200 - e1.hp) * e1.junk).sum() / (e1.junk ** 2).sum()           # 每次碎片的伤害（过原点回归）
sd_j = (200 - e1.hp)[e1.junk == 1].std()
print(len(e1) / N, e1.pirates.sum(), round(lam_a, 3), round(lam_j, 3), round(mu_j, 1), round(sd_j, 1))

# E2 100 货、厚血、不带推进器：海盗
e2 = send(cargo=100, hp=200)
one = e2[(e2.pirates == 1) & (e2.junk == 0)]                            # 只挨了一次海盗
p_lo, p_hi = (200 - one.hp).min(), (200 - one.hp).max()
print(len(e2) / N, round(np.exp(-lam_a), 3), round(p_lo, 1), round(p_hi, 1), (one.cargo / 100).value_counts().to_dict())

# E3 50 货：海盗次数和货量成正比吗；E4 四门炮：每门 ×0.9 吗
e3 = send(cargo=50, hp=250)
e4 = send(cargo=100, hp=180, cannons=4)
one4 = e4[(e4.pirates == 1) & (e4.junk == 0)]
b = e3.pirates.mean() / 50                    # E3 血最厚、货最少，几乎没有船被海盗打沉，偏差最小
print(round(e2.pirates.mean() / 100, 4), round(b, 4), round((180 - one4.hp).mean() / (200 - one.hp).mean(), 3))


def sim(cargo, hp, cannons, thrusters, n=20000, seed=0):
    r = np.random.default_rng(seed)                                     # 每个配置用同一个种子：比较更稳
    K = np.arange(8)
    jm = r.poisson(lam_j, n)[:, None] > K                               # 第 i 次碎片发生了没有
    pm = r.poisson(b * cargo, n)[:, None] > K                           # 第 i 次海盗发生了没有
    dmg = (r.normal(mu_j, sd_j, (n, 8)) * jm).sum(1) + (r.uniform(p_lo, p_hi, (n, 8)) * pm).sum(1) * 0.9 ** cannons
    keep = np.where(pm, r.choice([0.3, 0.7], (n, 8)), 1.0).prod(1)      # 每次海盗留下 30% 或 70%
    alive = (r.poisson(lam_a, n) <= thrusters) & (dmg < hp)
    return (alive * np.floor(cargo * keep)).mean()                      # 每艘平均送到的货


grid = pd.DataFrame([dict(t=t, c=c, hp=h, cargo=300 - 20 * t - 5 * c - h, v=sim(300 - 20 * t - 5 * c - h, h, c, t))
                     for t in (1, 2, 3) for c in range(7) for h in range(100, 201, 5)])
print(grid.sort_values("v", ascending=False).head(5).round(2).to_string(index=False))

# E5 试跑最优配置，核对模型
best = grid.loc[grid.v.idxmax()]
e5 = send(cargo=int(best.cargo), hp=int(best.hp), cannons=int(best.c), thrusters=int(best.t))
print(len(e5) / N, round(e5.cargo.sum() / N, 2), round(best.v, 2))      # 生还率、实际每艘送到的货、模型预测
