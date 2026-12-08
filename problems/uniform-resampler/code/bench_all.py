"""测速：C++ 跑 3 次、Python 每项跑 3 次，都取最快的一次，写入 results/bench.csv。
测速数字依赖机器，所以不在生成网站时重跑；换机器后手动运行：python3 bench_all.py"""
import csv, platform, random, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from uniform_resampler import UniformResampler, sample_skewed
from exam_versions import ExamResampler

subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-o", "/tmp/ur_bench", str(HERE / "bench.cpp")], check=True)
best = {}
for _ in range(3):
    out = subprocess.run(["/tmp/ur_bench"], capture_output=True, text=True, check=True).stdout
    k = None
    for line in out.splitlines():
        if line.startswith("k = "):
            k = int(line.split("=")[1])
        m = re.match(r"\s+(incremental min|naive min_element)\s+([\d.]+) ns", line)
        if m:
            key = ("C++", "增量最小值" if m.group(1).startswith("inc") else "每次扫一遍", k)
            best[key] = min(best.get(key, 1e18), float(m.group(2)))

src = random.Random(0)
xs = [sample_skewed(src) for _ in range(1_000_000)]
for k in (20, 1024):
    for name, make, n in [("增量最小值", lambda: UniformResampler(0, 1, k, seed=1), 1_000_000),
                          ("每次扫一遍", lambda: ExamResampler(0, 1, k, rng=random.Random(1)), 1_000_000 if k == 20 else 100_000)]:
        for _ in range(3):
            r = make(); t = time.perf_counter()
            for x in xs[:n]:
                r.offer(x)
            ns = (time.perf_counter() - t) / n * 1e9
            best[("Python", name, k)] = min(best.get(("Python", name, k), 1e18), ns)

cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
with open(HERE.parent / "results" / "bench.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["language", "version", "k", "ns_per_sample", "machine"])
    for (lang, name, k), ns in sorted(best.items()):
        w.writerow([lang, name, k, round(ns, 1), f"{cpu}; Python {platform.python_version()}; g++ -O2"])
print(open(HERE.parent / "results" / "bench.csv").read())
