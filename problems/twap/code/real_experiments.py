"""在第 4 题 5 天的真实成交上做两件事，结果写到 ../results/：

1. real_scan.csv：直接在真实成交里找等间隔链，有多少条、通过"不是巧合"检验的有多少条。
2. injection.csv：把已知的 TWAP 母单注入真实成交流，看能找回多少。注入只影响"买方、q 手"这一组，
   所以每次只需要在这一组里重新找链；其他组里的假链每天、每个容差只算一次。

成交来自第 4 题的推断：最优档队首的删除，按（时间戳，方向）合成一笔主动单，正好对应"一张子单 = 一行"。
运行：python real_experiments.py   （需要第 4 题的缓存已经建好）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lob-code-test" / "code"))
import data  # noqa: E402
from pipeline import infer_trades  # noqa: E402
import twap as tw  # noqa: E402

OUT = HERE.parent / "results"


def real_tape(day):
    tr = infer_trades(data.l3(day))
    t0 = tr.ts.min()
    return pd.DataFrame({"t": (tr.ts - t0) / 1e6, "side": tr.s.astype(int), "price": tr.first_px,
                         "qty": tr.qty.astype(int), "parent": -1})


if __name__ == "__main__":
    tapes = {d: real_tape(d) for d in data.DAYS}
    pd.DataFrame([[d, len(T), T.t.max(), (T.side > 0).mean()] for d, T in tapes.items()],
                 columns=["day", "trades", "seconds", "buy_share"]).to_csv(OUT / "real_days.csv", index=False)

    # ---------- 1. 真实成交里的等间隔链 ----------
    scan, sig = [], []
    for tol in [0.05, 0.6]:
        for d, T in tapes.items():
            det = tw.detect(T, tol=tol, m_min=5)
            ok = det[det.surprise < 0.05]
            top = det.sort_values("m", ascending=False).head(1)
            scan.append([d, tol, len(det), len(ok), int(top.m.iloc[0]) if len(top) else 0,
                         float(top.surprise.iloc[0]) if len(top) else np.nan])
            for _, r in ok.iterrows():
                sig.append([d, tol, r.side, r.qty, r["dt"], r["m"], r.start, r.end, r.surprise])
            print(scan[-1], flush=True)
    pd.DataFrame(scan, columns=["day", "tol", "chains_m5", "significant", "longest_m", "longest_surprise"]).to_csv(OUT / "real_scan.csv", index=False)
    pd.DataFrame(sig, columns=["day", "tol", "side", "qty", "dt", "m", "start", "end", "surprise"]).to_csv(OUT / "real_significant.csv", index=False)

    # ---------- 2. 注入实验 ----------
    rng = np.random.default_rng(7)
    rows = []
    configs = [(0.0, 0.05, True), (0.3, 0.6, False), (0.3, 0.6, True), (1.0, 2.0, False), (1.0, 2.0, True)]
    for jitter, tol, refit in configs:
        n_dt = (120 - 0.5) / (2 * tol)
        for q in [1, 2, 5, 20]:
            for rep in range(10):
                d = data.DAYS[rep % 5]
                T = tapes[d]
                g = T[(T.side == 1) & (T.qty == q)]
                ch = tw.twap_children(rng.uniform(60, T.t.max() - 200), 6.5, q, 20, 1, 0, rng, jitter)
                grp = pd.concat([g, ch], ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)
                t = grp.t.to_numpy()
                found = []
                best_share = 0.0
                for chain, dt in tw.find_chains(t, tol, 5, refit=refit):
                    if tw.chain_surprise(t, chain, tol, n_dt) >= 0.05:
                        continue
                    par = grp.parent.to_numpy()[chain]
                    found.extend(np.array(chain)[par >= 0])
                    best_share = max(best_share, (par >= 0).sum() / len(ch))
                rows.append([jitter, tol, refit, q, d, len(set(found)) / len(ch), best_share >= 0.5])
            print(jitter, tol, refit, q, np.mean([r[5] for r in rows[-10:]]), flush=True)
    pd.DataFrame(rows, columns=["jitter", "tol", "refit", "q", "day", "recall", "parent_found"]).to_csv(OUT / "injection.csv", index=False)
