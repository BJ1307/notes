"""考场操作清单那一页：四种“另一种隐藏规则”下的最优配置，以及照搬默认答案的损失（约 2 分钟）。"""
from pathlib import Path

import pandas as pd

import ships as S

OUT = Path(__file__).resolve().parent / "data" / "variants.csv"
DEFAULT = dict(junk_shield=False, ast=2, cannons=3, hp=145, cargo=100)      # 本页模型下的答案

if __name__ == "__main__":
    rows = []
    for k, (par, desc) in S.VARIANTS.items():
        g = S.best_config(par=par)
        b = g.iloc[0]
        d, sv = S.expected_delivery(DEFAULT["cargo"], DEFAULT["hp"], DEFAULT["cannons"], False, DEFAULT["ast"], par=par)
        rows.append(dict(variant=k, desc=desc, junk_shield=bool(b.junk_shield), ast=int(b.ast), cannons=int(b.cannons),
                         hp=int(b.hp), cargo=int(b.cargo), best=round(b.delivered, 3), best_survive=round(b.survive, 4),
                         default=round(d, 3), default_survive=round(sv, 4)))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT, index=False)
