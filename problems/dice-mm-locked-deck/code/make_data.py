"""把动态规划和模拟的结果存到 data/results.json（网页直接读）。"""
import json
from pathlib import Path

import numpy as np

import chips as K


def stake_equiv(polC, polW, t, x):
    """这一轮拿出多少筹码；如果这一轮先加倍再做市，换算成加倍之前的数（加倍后下 2s 和加倍前下 s 一样）。"""
    a, m, st = polC[t][x]
    if a == "做市":
        return st
    if a == "加倍":
        return polW[t][min(2 * x, 400)][2] / 2
    return None


def main():
    out = {}
    for label, markets in (("all", K.MARKETS), ("fair", {"公平": 0.5, "事实": 0.45})):
        C, W, polC, polW = K.solve(5, "log", 400, markets=markets)
        out[f"log_{label}"] = dict(
            ce=[K.ce(C[t][40], "log") for t in range(6)],
            stake={t: [stake_equiv(polC, polW, t, x) for x in range(0, 201)] for t in range(1, 6)},
            market={t: [polC[t][x][1] for x in range(0, 201)] for t in range(1, 6)},
            action={t: [polC[t][x][0] for x in range(0, 201)] for t in range(1, 6)})
        Cl, _, pl, _ = K.solve(5, "linear", 2600, markets=markets)
        out[f"lin_{label}"] = dict(ev=[float(Cl[t][40]) for t in range(6)], first=list(pl[5][40]))
    sims = {}
    rng = np.random.default_rng(3)
    for name in ("log",):
        f = K.simulate(5, "log", 40000, seed=11)
        sims["log"] = f
    # 风险中性：每轮全押信息 market，最后 x > 40 加倍
    wins = rng.random((40000, 5)) < 0.6
    allin = np.where(wins.all(axis=1), 2 * 40 * 32, 40)
    sims["allin"] = allin
    out["sim"] = {k: dict(mean=float(v.mean()), ce=float(np.exp(np.log(np.maximum(v, 1e-9)).mean())) if (v > 0).all() else 0.0,
                          p_below80=float((v < 80).mean()), p_le40=float((v <= 40).mean()),
                          q=[float(np.quantile(v, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
                          hist=np.histogram(v, bins=np.arange(0, 400, 10))[0].tolist()) for k, v in sims.items()}
    Path("data").mkdir(exist_ok=True)
    Path("data/results.json").write_text(json.dumps(out, ensure_ascii=False))
    return out


if __name__ == "__main__":
    r = main()
    print({k: v for k, v in r.items() if k != "sim" and not k.startswith("log")})
    print({k: v["ce"] for k, v in r.items() if k.startswith("log")})
    print(r["sim"]["log"]["mean"], r["sim"]["log"]["ce"], r["sim"]["log"]["p_below80"], r["sim"]["log"]["p_le40"], r["sim"]["log"]["q"])
    print(r["sim"]["allin"]["mean"], r["sim"]["allin"]["p_le40"])
