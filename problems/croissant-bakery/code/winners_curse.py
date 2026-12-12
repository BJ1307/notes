"""挑最大值的陷阱：20 个随机世界，只跑前两段（比例、质量、价格扫描），
比较“直接在扫描点上挑最大”和“先拟合曲线再挑”选出来的报价，用模拟器的真实期望需求算它们真正值多少。"""
import json
from pathlib import Path

import numpy as np

import bakery as B
import sim


def true_weekday_profit(world, ratio, m, p):
    g = np.array(ratio) * m
    return (p - float(g @ sim.COST_MEAN)) * world.expected_demand(g, p, False)


def one(seed):
    w = sim.Bakery(seed)
    grid = B.ratio_grid()
    rows = w.run(B.scheduled(B.ratio_plan(grid), 0, sim.START), B.weekdays_needed(len(grid), w))
    sold = [next(r["sold"] for r in rows if r.get("phase") == "ratio" and r["key"] == i) for i in range(len(grid))]
    centres = B.find_segments(grid, sold)
    rows += w.run(B.scheduled(B.curve_plan(centres), 0, sim.START), B.weekdays_needed(len(B.curve_plan(centres)), w))
    v_raw, k_raw, m_raw, p_raw, _ = B.raw_choice(centres, rows, sim.COST_MEAN)
    segs = B.fit_segments(centres, rows)
    offers = [B.best_offer(s, sim.COST_MEAN) for s in segs]
    k_fit = int(np.argmax([o[3] for o in offers])); m_fit, p_fit = offers[k_fit][:2]
    oracle = B.oracle_static(w, sim.TYPES[0]["ratio"])
    return dict(seed=seed, raw=true_weekday_profit(w, centres[k_raw]["ratio"], m_raw, p_raw), raw_claim=v_raw,
                fit=true_weekday_profit(w, segs[k_fit]["ratio"], m_fit, p_fit), fit_claim=offers[k_fit][3],
                oracle=true_weekday_profit(w, sim.TYPES[0]["ratio"], oracle[1], oracle[2]),
                raw_pick=(k_raw, m_raw, p_raw), fit_pick=(k_fit, m_fit, round(p_fit, 2)))


if __name__ == "__main__":
    out = [one(s) for s in range(20)]
    Path("data/winners_curse.json").write_text(json.dumps(out, ensure_ascii=False, default=float))
    for o in out:
        print(o["seed"], round(o["raw"]), round(o["raw_claim"]), o["raw_pick"], "|", round(o["fit"]), round(o["fit_claim"]), o["fit_pick"], "| 上帝", round(o["oracle"]))
    print("平均：直接挑", np.mean([o["raw"] for o in out]), "（自己以为", np.mean([o["raw_claim"] for o in out]), "）  拟合后挑", np.mean([o["fit"] for o in out]),
          "（自己以为", np.mean([o["fit_claim"] for o in out]), "）  上帝", np.mean([o["oracle"] for o in out]))
