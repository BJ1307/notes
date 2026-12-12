"""模拟各种报法，结果存到 data/results.json（网页直接读，渲染时不再模拟）。"""
import json
from pathlib import Path

import numpy as np

import snakes as S

POLICIES = [("A", {}), ("AB", dict(fill=1)), ("AB", dict(fill=2)), ("AB", dict(fill=3)),
            ("ABskip", dict(fill=1)), ("ABskip", dict(fill=2)), ("ABskip", dict(fill=3))]


def key(pol, kw):
    return pol + ("" if not kw else f"_f{kw['fill']}")


def main(games=20_000):
    out = {}
    for name in S.BOARDS:
        out[name] = {"ET": S._E(name)[1], "A_exact": S.expected_pnl_A(name)}
        for pol, kw in POLICIES:
            r = S.simulate(name, pol, games, seed=7, **kw)
            hist, edges = np.histogram(r["pnl"], bins=np.arange(-200, 201, 4))
            out[name][key(pol, kw)] = dict(mean=r["mean"], sd=r["sd"], na=r["na"], nb=r["nb"], maxinv=r["maxinv"],
                                           p_loss=float((r["pnl"] < 0).mean()), hist=hist.tolist(), edges=edges.tolist())
    Path("data").mkdir(exist_ok=True)
    Path("data/results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    res = main()
    for name, d in res.items():
        print(name, {k: (round(v["mean"], 2), round(v["sd"], 2)) for k, v in d.items() if isinstance(v, dict)})
