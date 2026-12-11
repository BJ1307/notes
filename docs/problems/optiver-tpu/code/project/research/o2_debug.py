"""Why did the eager sell@offset3 strategy (completion k=7) win only 50% when the oracle wins 88% at k=7?"""
import sys; sys.path.insert(0, "tools")
import numpy as np, pandas as pd, re
from tpulib import *
q = load_quotes()
prog = open("/private/tmp/claude-501/-Users-jjy-squarepoint-prep/560852aa-bd2c-4bce-9476-c536ceb69bfb/scratchpad/tpu_task/work/e100.tpu").read()
r = run(prog)
print("sell@3 qty100:", r)
# reconstruct emitted orders from --orders trace
import subprocess, tempfile, pathlib
d = pathlib.Path(tempfile.mkdtemp()); (d/"p.tpu").write_text(prog)
tr = subprocess.run(["node","--no-warnings","tools/tpu.mjs","run",str(d/"p.tpu"),"--orders","400"],capture_output=True,text=True).stdout
rows = []
for line in tr.splitlines():
    m = re.match(r"\s*(\d+) \| (.{20}) \| (.*)", line)
    if m and m.group(3).strip().startswith("price"):
        rows.append(int(m.group(1)))
comp = np.array(rows)
# map each completion to the quote whose c0 is the latest <= comp
idx = np.searchsorted(q.c0.values, comp, side="right") - 1
o = q.iloc[idx].copy(); o["comp"] = comp; o["k"] = comp - o.c0
o["won"] = o.seq.isin(set(r.fills))
print(o.k.value_counts().head(), "\nwin rate by k:", o.groupby("k").won.mean().round(3).to_dict())
o["true_se"] = (o.bid - o.theo_at_c7) * o.bq
print("win rate by true sell edge bucket:", o.groupby(pd.cut(o.true_se, [-1e9, 0, 25, 100, 1e9])).won.agg(["mean","size"]).round(3).to_dict())
