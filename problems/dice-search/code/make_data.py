"""生成页面用的模拟结果 sim.npz（约 8 分钟）：每种策略在同样的牌局（同样的骰子排列和点数）上的总花费。
用法：python3 make_data.py"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402

EXE = cpprun.compile_cpp(str(HERE / "dice.cpp"))
N = 20000
jobs = {"naive": [(N, 0)], "interview": [(N, 0)], "index": [(N, 0)], "myopic": [(5000, 0)],
        "cindex": [(N // 2, 0), (N // 2, N // 2)]}                   # 慢的分两段并行
procs = []
for mode, parts in jobs.items():
    for games, g0 in parts:
        procs.append((mode, subprocess.Popen([str(EXE), mode, str(games), "1", str(g0)], stdout=subprocess.PIPE, text=True)))
out = {}
for mode, p in procs:
    a = np.array([[float(x) for x in line.split()] for line in p.communicate()[0].strip().splitlines()])
    out.setdefault(mode, []).append(a)
data = {}
for mode, parts in out.items():
    a = np.vstack(parts)
    data[mode + "_cost"] = a[:, 0]
    data[mode + "_rolls"] = a[:, 1]
np.savez_compressed(HERE / "sim.npz", **data)
print({k: (len(v), round(float(v.mean()), 2)) for k, v in data.items() if k.endswith("_cost")})
