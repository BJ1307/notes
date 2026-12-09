"""递归 DFS 在长链上什么时候会出问题。结果写到 ../results/recursion.csv。

三种情况：默认递归上限；把上限调到一千万；上限调到一千万、但递归经过 C 实现的函数（functools.lru_cache）。
每种情况在单独的子进程里跑，互不影响。运行：python recursion_check.py
"""
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {
    "默认上限（1000）": "import topo; topo.dependency_order_dfs(chain)",
    "上限调到 10^7": "import sys, topo; sys.setrecursionlimit(10**7); topo.dependency_order_dfs(chain)",
    "上限 10^7，但递归经过 lru_cache": "import sys, topo; sys.setrecursionlimit(10**7); topo.heights(chain)",
}
rows = []
for L in [900, 1100, 4000, 6000, 100_000, 1_000_000]:
    row = [f"{L:,}"]
    for code in CASES.values():
        prog = f"chain = {{f'n{{i}}': {{f'n{{i-1}}'}} for i in range({L} - 1, 0, -1)}}\n" + code.replace("; ", "\n")
        r = subprocess.run([sys.executable, "-c", prog], cwd=HERE, capture_output=True, text=True)
        if r.returncode == 0:
            row.append("正常")
        elif "RecursionError" in r.stderr:
            row.append("RecursionError")
        else:
            row.append(f"进程崩溃（返回码 {r.returncode}）")
    rows.append(row)
    print(row, flush=True)
with open(os.path.join(HERE, "..", "results", "recursion.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows([["链长"] + list(CASES)] + rows)
