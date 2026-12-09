"""测速：编译运行 topo.cpp，再在同样规模的图上测 Python 的几种写法。结果写到 ../results/bench.csv。
测速和机器有关，所以不在生成网页时重跑；讲义只读 csv。

运行：python bench_all.py
"""
import csv
import graphlib
import os
import platform
import random
import subprocess
import sys
import time

sys.setrecursionlimit(10_000)
from topo import dependency_order, dependency_order_dfs, dependency_order_dfs_iter, check

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)
rows = []

# ---------- C++ ----------
subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-o", "/tmp/topo_bench", os.path.join(HERE, "topo.cpp")], check=True)
cpp = subprocess.run(["/tmp/topo_bench"], capture_output=True, text=True, check=True).stdout
cases = []
for line in cpp.splitlines():
    f = line.split(",")
    if f[0] == "bench":
        rows.append(["C++", "Kahn（整数编号）", f[1], int(f[2]), int(f[3]), float(f[4]), float(f[5])])
    elif f[0] == "case":
        cases.append(f[1:])
with open(os.path.join(OUT, "cpp_cases.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows([["例子", "输出", "结果"]] + cases)


# ---------- Python ----------
def build(which, rng):
    if which == "random":
        n, deps = 200_000, {}
        for _ in range(1_000_000):
            a, b = rng.randrange(n), rng.randrange(n)
            if a == b:
                continue
            a, b = max(a, b), min(a, b)
            deps.setdefault(f"n{a}", set()).add(f"n{b}")
        return deps
    n = 1_000_000
    return {f"n{i}": {f"n{i-1}"} for i in range(1, n)}


def graphlib_order(deps):
    return list(graphlib.TopologicalSorter(deps).static_order())


impls = [("Kahn（考场版，字符串字典）", dependency_order),
         ("DFS 后序，非递归", dependency_order_dfs_iter),
         ("标准库 graphlib", graphlib_order)]
rng = random.Random(1)
for which in ["random", "chain"]:
    deps = build(which, rng)
    E = sum(len(v) for v in deps.values())
    for name, fn in impls:
        best = 1e18
        for _ in range(3):
            t0 = time.perf_counter()
            out = fn(deps)
            best = min(best, (time.perf_counter() - t0) * 1000)
        ok, _ = check(deps, out) if which == "random" else (len(out) == len(deps) + 1, "")
        assert ok, (name, which)
        rows.append(["Python", name, which, len(out), E, round(best, 1), ""])
        print(rows[-1], flush=True)

with open(os.path.join(OUT, "bench.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["语言", "写法", "图", "节点数", "边数", "总毫秒", "其中 Kahn 循环毫秒"])
    w.writerows(rows)
with open(os.path.join(OUT, "machine.txt"), "w") as fh:
    cpu = subprocess.run(["bash", "-c", "lscpu | grep 'Model name' | sed 's/.*: *//'"], capture_output=True, text=True).stdout.strip()
    fh.write(f"{cpu}; {os.cpu_count()} 核; Python {platform.python_version()}; g++ -O2\n")
print(open(os.path.join(OUT, "machine.txt")).read())
