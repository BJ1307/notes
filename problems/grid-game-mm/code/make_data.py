"""编译并运行 C++ 精确解，把结果存进 data/（约 15 秒）：
results.json   每种摆法的期望、标准差、分数分布、每条线填满的概率等，最优和故意压分的期望
first_card.csv 第一张牌放在每个格子以后的最优价值
example.json   一局示范：每一步每个合法格子的最优价值，以及最优 / 覆盖 / 斜带三种摆法各放哪
"""
import json
import random
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

import grid as G

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SRC = HERE.parent / "cpp" / "grid_dp.cpp"
EXAMPLE_SEED = 17


def run_cpp(nv=10, copies=4, table=None):
    exe = Path(tempfile.gettempdir()) / "grid_dp_build"
    subprocess.run(["g++", "-O2", "-std=c++17", str(SRC), "-o", str(exe)], check=True)
    args = [str(exe), str(nv), str(copies)] + ([str(table)] if table else [])
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def parse(out):
    res = {"policies": {}}
    for line in out.splitlines():
        t = line.split()
        if t[0] in ("EV_max", "EV_min"):
            res[t[0]] = float(t[1])
        elif t[0] == "states":
            res["states"] = int(t[1])
        elif t[0] == "policy":
            res["policies"][t[1]] = dict(ev=float(t[3]), sd=float(t[5]), pfull=float(t[7]))
        elif t[0] in ("pline", "sline", "filled", "cellmean", "cellp"):
            res["policies"][t[1]][t[0]] = [float(x) for x in t[2:]]
        elif t[0] == "where":
            res["policies"][t[1]].setdefault("where", {})[int(t[2])] = [float(x) for x in t[3:]]
        elif t[0] == "hist":
            res["policies"][t[1]]["hist"] = {int(a): float(b) for a, b in (x.split(":") for x in t[2:])}
        elif t[0] == "first":
            res["first"] = {int(a): int(b) for a, b in (x.split(":") for x in t[1:])}
    return res


def example_game(V, seed=EXAMPLE_SEED):
    d = G.deck()
    random.Random(seed).shuffle(d)
    g, steps = (0,) * 9, []
    for v in d:
        q = V.q(g, v)
        if not q:
            steps.append(dict(card=v, grid=list(g), q={}, opt=None, cover=None, band=None))
            break
        opt = max(q, key=q.get)
        steps.append(dict(card=v, grid=list(g), q={int(k): round(x, 2) for k, x in q.items()}, opt=int(opt),
                          cover=G.choose("cover", g, v), band=G.choose("band", g, v)))
        g = G.place(g, opt, v)
        if all(g):
            break
    return dict(seed=seed, deck=d[:len(steps) + 3], steps=steps, final=list(g), score=G.score(g))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    table = Path(tempfile.gettempdir()) / "grid_vopt.bin"
    res = parse(run_cpp(table=table))
    res["small_5x2"] = parse(run_cpp(5, 2))["EV_max"]
    (DATA / "results.json").write_text(json.dumps(res))
    V = G.ValueTable(table)
    rows = [dict(card=v, cell=i, value=round(V(G.place((0,) * 9, i, v)), 3)) for v in range(1, 11) for i in range(9)]
    pd.DataFrame(rows).to_csv(DATA / "first_card.csv", index=False)
    (DATA / "example.json").write_text(json.dumps(example_game(V)))
    print("done", res["EV_max"], res["EV_min"])
