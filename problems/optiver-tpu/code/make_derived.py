"""从原始项目目录生成讲义用的小数据文件（derived/）。

原始项目里有题目自带的模拟器 tpu.wasm（17 MB）和从模拟器导出的整天数据（theo.npy 16 MB）。
这两样不放进笔记仓库：模拟器是题目方的文件，数据太大。讲义里的图只需要从它们算出来的小表，
所以这里一次性算好，存成几个压缩过的 CSV / 文本文件。

用法：python make_derived.py /path/to/optiver_tpu
（需要 node；会真实运行 v5 两次，约半分钟。）
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent / "derived"
OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(SRC / "research"), str(SRC / "tools")]

SYM = ["GPUNV", "LIBAI", "SPCE", "ZAI"]
TH = np.load(SRC / "data" / "theo.npy")
q = pd.read_csv(SRC / "data" / "quotes.csv")
q["si"] = q.sym.map({s: i for i, s in enumerate(SYM)})

# 1. 报价表 + 每条报价在 c0+k（k = 0..13）时刻的 theo
for k in range(14):
    q[f"th{k}"] = TH[np.minimum(q.c0 + k, len(TH) - 1), q.si].round(5)
q.drop(columns=["si"]).to_csv(OUT / "quotes_theo.csv.gz", index=False)

# 2. theo 的逐时钟增量方差（每个品种），以及几段样本路径
inc = np.diff(TH, axis=0)
pd.DataFrame({"sym": SYM, "sd_per_clock": inc.std(axis=0), "first": TH[0], "last": TH[-1],
              "min": TH.min(axis=0), "max": TH.max(axis=0)}).to_csv(OUT / "theo_stats.csv", index=False)
step = 50
pd.DataFrame(TH[::step], columns=SYM).assign(clock=np.arange(0, len(TH), step)).round(4).to_csv(
    OUT / "theo_every50.csv.gz", index=False)

# 3. 胜率曲线（o1）与每场比赛的对手到达时刻（o5）
pd.read_csv(SRC / "results" / "o1_latency_curve.csv").to_csv(OUT / "o1_latency_curve.csv", index=False)
r = pd.read_csv(SRC / "results" / "o5_races.csv")
r[["seq", "sym", "side", "qty", "px", "edge", "unit", "tcomp"]].to_csv(OUT / "o5_races.csv.gz", index=False)

# 4. 真实运行 v5（带日志）：状态快照、每张订单的来源、成交列表
import gen_v4
from tpulib import run, logs

kw = dict(FBAUTO=True, FB=10, Q=100000, NODH=True, SELLTH=True, DUMPL=True)
prog_log = gen_v4.gen(LOG=True, **kw)
res = run(prog_log)
lg = logs(prog_log).splitlines()
st = [l.split()[1:] for l in lg if l.startswith("STATE")]
pd.DataFrame(st, columns="clock slot side kappa fbe vs vb".split()).to_csv(OUT / "v5_state.csv", index=False)
od = [l.split()[1:] for l in lg if l.startswith("ORD")]
o = pd.DataFrame(od, columns="clock mode sym side seq".split())
o["won"] = o.seq.astype(float).astype(int).isin(set(res.fills))
o.to_csv(OUT / "v5_orders.csv.gz", index=False)
qs = [l.split()[1:] for l in lg if l.startswith("QS")]
pd.DataFrame(qs, columns="seq st sside ready".split()).to_csv(OUT / "v5_line_state.csv.gz", index=False)
(OUT / "v5_summary.txt").write_text(str(res) + "\n")

# 5. 真实的时钟轨迹：示例程序和 v5 前几张单附近的输入线 / 输出线
def trace(path, n):
    p = subprocess.run(["node", "--no-warnings", str(SRC / "tools" / "tpu.mjs"), "run", str(path), "--orders", str(n)],
                       capture_output=True, text=True, timeout=600)
    return p.stdout

(OUT / "trace_take.txt").write_text(trace(SRC / "strategies" / "00_example_take.tpu", 2))
(OUT / "trace_v5.txt").write_text(trace(SRC / "strategies" / "v5.tpu", 40))
print("done:", sorted(x.name for x in OUT.iterdir()))

# 6. 前 30,000 个时钟的 LIBAI、GPUNV 完整 theo（画"穿越"例子用）
pd.DataFrame({"LIBAI": TH[:30000, 1].round(4), "GPUNV": TH[:30000, 0].round(4)}).to_csv(
    OUT / "theo_first30000.csv.gz", index=False)

# 7. 第 3 页练习 3（看到 bid 就决定卖）：第一张订单附近的轨迹和整天的结果
EX3 = Path(__file__).resolve().parent / "exercises" / "ex3_sell_at_bid.tpu"
(OUT / "trace_ex3.txt").write_text(trace(EX3, 1))
p = subprocess.run(["node", "--no-warnings", str(SRC / "tools" / "tpu.mjs"), "run", str(EX3)], capture_output=True, text=True, timeout=600)
(OUT / "ex3_summary.txt").write_text("\n".join(p.stdout.strip().splitlines()[-2:]) + "\n")
