"""生成英文版页面用的结果 english.npz（约 4 分钟）。用法：python3 make_english.py"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "shared")); sys.path.insert(0, str(HERE))
import cpprun  # noqa: E402
import english as E  # noqa: E402

EXE = cpprun.compile_cpp(str(HERE / "english.cpp"))
procs = {p: subprocess.Popen([str(EXE), "deck", p, n, "1"], stdout=subprocess.PIPE, text=True)
         for p, n in (("greedy", "3000"), ("roll", "3000"), ("roll2", "3000"), ("roll3", "300"), ("clair", "3000"))}
allv = E.run_all(EXE)                                                     # 84 种选法的精确期望
keys = sorted(allv, key=allv.get, reverse=True)
best = keys[0]
ev, s, k = E.run_dist(EXE, best, 200000, 11)                              # 最好的选法：按最优策略玩 20 万局
extra = {t: E.run_dist(EXE, t, 0, 1)[0] for t in ((1, 3, 9), (1, 9, 9), (3, 9, 9), (9, 9, 9))}  # 9 = 空白：只选两张、一张、不选
data = dict(triples=np.array(keys), evs=np.array([allv[t] for t in keys]), best_ev=ev, best_s=s, best_k=k,
            ev_13=extra[(1, 3, 9)], ev_1=extra[(1, 9, 9)], ev_3=extra[(3, 9, 9)], ev_0=extra[(9, 9, 9)])
for p, pr in procs.items():
    data["deck_" + p] = np.array([int(x) for x in pr.communicate()[0].split()])
np.savez_compressed(HERE / "english.npz", **data)
print(best, ev, {p: round(float(data["deck_" + p].mean()), 2) for p in procs})
