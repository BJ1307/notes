"""预先跑好正式部署那几张“配置 → 每艘平均送到多少货”的表，存进 data/（每张约 30 秒）。

grid_true.csv   真实参数，预算 300、HP 从 0 开始
grid_est.csv    用 E1–E4 估计出的参数
grid_base100.csv 真实参数，预算 200、基础 HP 100（另一种题面），用来核对两种题面等价
grid_notheft.csv 估计参数但忽略海盗抢货（常见错误）
grid_final.csv  E5 试跑后，用全部试发重新估海盗频率，再优化一次
"""
from pathlib import Path

import pandas as pd

import ships as S

OUT = Path(__file__).resolve().parent / "data"


def run_experiments(par=S.TRUE):
    obs = {k: S.observe(cfg, par, seed=i + 1) for i, (k, (cfg, _)) in enumerate(S.PLAN.items()) if cfg}
    return obs, S.estimate(obs["E1"], obs["E2"], obs["E3"], obs["E4"])


def pilot(est, grid_est):
    """E5：按 E1–E4 的最优配置试跑，再把 E2、E3、E5 合起来重估海盗频率。"""
    r = grid_est.iloc[0]
    cfg = dict(cargo=int(r.cargo), hp=int(r.hp), cannons=int(r.cannons), ast_shields=int(r.ast))
    e5 = S.observe(cfg, seed=5)
    pe = est_par(est)
    dmg = {k: pe[k] for k in ("lam_j", "mu_j", "sd_j", "p_lo", "p_hi")}
    return cfg, e5, dmg


def refit_b(obs, cfg, e5, dmg):
    c2, c3 = S.PLAN["E2"][0], S.PLAN["E3"][0]
    return S.fit_pooled_rate([(obs["E2"], c2["cargo"], c2["hp"], 0), (obs["E3"], c3["cargo"], c3["hp"], 0),
                              (e5, cfg["cargo"], cfg["hp"], cfg["cannons"])], dmg)


def est_par(est):
    lo, hi = est["kept_values"][0], est["kept_values"][-1]          # 留下 0.3 或 0.7 → 抢走 0.7 或 0.3
    return dict(S.TRUE, steal=(round(1 - hi, 2), round(1 - lo, 2)),
                **{k: est[k] for k in ("lam_a", "lam_j", "mu_j", "sd_j", "b", "p_lo", "p_hi")})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    obs, est = run_experiments()
    pe = est_par(est)
    for name, kw in (("grid_true", {}), ("grid_est", dict(par=pe)), ("grid_base100", dict(budget=200, base_hp=100)),
                     ("grid_notheft", dict(par=dict(pe, steal=(0.0, 0.0))))):
        S.best_config(**kw).round(4).to_csv(OUT / f"{name}.csv", index=False)
        print(name, "done")
    cfg, e5, dmg = pilot(est, pd.read_csv(OUT / "grid_est.csv"))
    b_all = refit_b(obs, cfg, e5, dmg)
    S.best_config(par=dict(pe, b=b_all)).round(4).to_csv(OUT / "grid_final.csv", index=False)
    print("grid_final done", b_all)
