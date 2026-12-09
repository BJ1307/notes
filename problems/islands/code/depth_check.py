"""递归 flood 能撑多大的网格：全是陆地的 N×N 网格，递归深度约 N²。
Python 金标准（setrecursionlimit(10**7)）和 C++ 递归版（默认 8 MB 栈）各试一遍，子进程里跑，崩了也不影响主进程。
运行：python code/depth_check.py  → results/depth.csv"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = """
import sys, time; sys.path.insert(0, {code!r})
import islands as I
N = {N}; g = [[0] * N for _ in range(N)]
t = time.time(); r = I.largest_island(g); print(r, round(time.time() - t, 2))
"""
CPP = r"""
#define main demo_main
#include "{src}"
#undef main
#include <chrono>
int main(int argc, char** argv) {
    int N = atoi(argv[1]);
    Grid g(N, vector<int>(N, 0)), h = g;
    auto t = chrono::steady_clock::now();
    int r = argv[2][0] == 'r' ? largest_island(g) : largest_island_stack(h);
    double s = chrono::duration<double>(chrono::steady_clock::now() - t).count();
    cout << r << " " << s << "\n";
    return 0;
}
"""


def main():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "d.cpp").write_text(CPP.replace("{src}", str(HERE / "islands.cpp")))
    subprocess.run(["g++", "-std=c++17", "-O2", str(tmp / "d.cpp"), "-o", str(tmp / "d")], check=True)
    stack_kb = subprocess.run(["bash", "-c", "ulimit -s"], capture_output=True, text=True).stdout.strip()
    rows = []
    for N in [100, 250, 280, 1000, 2000]:
        for who, cmd in [("Python 递归（金标准）", [sys.executable, "-c", PY.format(code=str(HERE), N=N)]),
                         ("C++ 递归", [str(tmp / "d"), str(N), "r"]),
                         ("C++ 显式栈", [str(tmp / "d"), str(N), "s"])]:
            if who.startswith("Python") and N > 1000:
                continue
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            ok = r.returncode == 0 and r.stdout.split()[0] == str(N * N)
            sec = r.stdout.split()[1] if ok else ""
            rows.append([N, N * N, who, "成功" if ok else f"崩溃（返回码 {r.returncode}）", sec])
            print(rows[-1], flush=True)
    out = HERE.parent / "results" / "depth.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["N", "cells", "version", "result", "seconds"]); w.writerows(rows)
    (HERE.parent / "results" / "machine.txt").write_text(
        f"Python {sys.version.split()[0]}，g++ -O2，栈上限 ulimit -s = {stack_kb} KB\n")


if __name__ == "__main__":
    main()
