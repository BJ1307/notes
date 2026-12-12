"""生成页面用的模拟数据（约 8 分钟）：python3 make_data.py  →  sim.npz
所有策略用同一批牌局（同一个发牌种子），所以策略之间可以逐局配对比较。"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402

EXE = str(cpprun.compile_cpp(HERE / "cards.cpp"))
SEED = 101
JOBS = {                                           # 名字: (模式, 局数, 种子, 前瞻次数, 当作空白的技能)
    "heur": ("heur", 6000, SEED, 1, 0),
    "roll": ("roll", 3000, SEED, 48, 0),
    "roll2": ("roll2", 3000, SEED, 16, 0),
    "roll3": ("roll3", 300, SEED, 16, 0),
    "clair": ("clair", 3000, SEED, 1, 0),
}
for sk in range(15, 22):                           # 每张已知技能卡的价值：把它换成空白
    JOBS[f"mv2_{sk}"] = ("roll2", 1200, 71, 16, 1 << sk)
    JOBS[f"mvc_{sk}"] = ("clair", 3000, 72, 1, 1 << sk)
JOBS["mv2_base"] = ("roll2", 1200, 71, 16, 0)
JOBS["mvc_base"] = ("clair", 3000, 72, 1, 0)
JOBS["mv2_none"] = ("roll2", 1200, 71, 16, sum(1 << s for s in range(15, 22)))   # 一张技能都不算


def start(job):
    mode, games, seed, K, blank = job
    return subprocess.Popen([EXE, mode, str(games), str(seed), str(K), str(blank)], stdout=subprocess.PIPE, text=True)


if __name__ == "__main__":
    out, names = {}, list(JOBS)
    for i in range(0, len(names), 2):              # 两个核：一次跑两个
        procs = {n: start(JOBS[n]) for n in names[i:i + 2]}
        for n, p in procs.items():
            a = np.array([[int(x) for x in line.split()] for line in p.communicate()[0].splitlines() if line.strip()])
            out[n + "_s"], out[n + "_m"] = a[:, 0].astype(np.int16), a[:, 1].astype(np.int64)
            print(n, round(a[:, 0].mean(), 3), flush=True)
    np.savez_compressed(HERE / "sim.npz", **out)
