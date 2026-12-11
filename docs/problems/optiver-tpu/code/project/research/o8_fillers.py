"""Is there a 'filler' value that keeps the line busy (no idle gap) but is ignored by the exchange?
Prestage (6, order, LIBAI, ask, 100) then hold with FILLER every clock, fire the price at c0+4 for LIBAI sells."""
import sys, subprocess, tempfile, pathlib; sys.path.insert(0, "tools")
from tpulib import *
def prog(filler):
    return f'''
if fieldname() != "idle":
    put(fieldname(), fieldvalue())
if len(get("out", [])) == 0 and not get("staged", false):
    put("out", [6, "order", "LIBAI", "ask", 100])
    put("staged", true)
put("fire", false)
if get("staged") and len(get("out", [])) == 0 and fieldoffset() == 3 and fieldvalue() > 900 and fieldvalue() - theo("LIBAI") > 0.5:
    put("out", [fieldvalue()])
    put("staged", false)
    put("fire", true)
if len(get("out", [])) > 0:
    put("v", get("out")[0])
    put("out", pop(get("out")))
    data(get("v"))
elif get("staged") and clock() > 5:
    {filler}
else:
    idle
'''
fillers = {"idle (baseline)": "idle", 'data(idle)': "data(idle)", 'data(data(0))': "data(data(0))",
           'data([])': "data([])", 'data("idle")': 'data("idle")', 'data("")': 'data("")', 'data(false)': "data(false)"}
for name, f in fillers.items():
    d = pathlib.Path(tempfile.mkdtemp()); (d/"p.tpu").write_text(prog(f))
    p = subprocess.run(["node","--no-warnings","tools/tpu.mjs","run",str(d/"p.tpu")],capture_output=True,text=True,timeout=600)
    tail = (p.stdout.strip().splitlines() or [""])[-2:]
    err = (p.stderr.strip().splitlines() or [""])[:1]
    print(f"{name:16s} exit={p.returncode}  {' | '.join(tail)}  {err[0][:110]}")
