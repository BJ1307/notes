"""What exactly counts as a message (and costs a fee)? Send odd sequences and read the raw run output."""
import sys, subprocess, tempfile, pathlib; sys.path.insert(0, "tools")
from tpulib import *
def raw(sched, extra=()):
    d = pathlib.Path(tempfile.mkdtemp()); (d/"p.tpu").write_text(schedule_program(sched))
    p = subprocess.run(["node","--no-warnings","tools/tpu.mjs","run",str(d/"p.tpu"), *extra],capture_output=True,text=True,timeout=600)
    return (p.stdout.strip()[-400:] + " || " + p.stderr.strip()[:300]).replace("\n", " / ")
def seq(vals, start=100):
    return {start + i: v for i, v in enumerate(vals)}
cases = {
 "single 1":              seq([1]),
 "single 0":              seq([0]),
 "len2 (2,order)":        seq([2, "order"]),
 "len1 x3":               {100: 1, 110: 1, 120: 1},
 "(6,cancel,...)":        seq([6, "cancel", "LIBAI", "bid", 100, 1]),
 "incomplete 5 fields":   seq([6, "order", "LIBAI", "bid", 100]),
 "str len":               seq(["order", 6, "order", "LIBAI", "bid", 100, 1]),
 "len -1":                seq([-1]),
 "len 6.5":               seq([6.5, "order", "LIBAI", "bid", 100, 1, 1]),
 "len 3":                 seq([3, "order", "LIBAI"]),
 "len 7":                 seq([7, "order", "LIBAI", "bid", 100, 1, 1]),
 "price str":             seq([6, "order", "LIBAI", "bid", 100, "x"]),
 "price neg":             seq([6, "order", "LIBAI", "bid", 100, -5]),
 "qty 0":                 seq([6, "order", "LIBAI", "bid", 0, 1]),
 "sym unknown":           seq([6, "order", "NOPE", "bid", 100, 1]),
 "valid buy low":         seq([6, "order", "LIBAI", "bid", 100, 1]),
}
import concurrent.futures as cf
with cf.ThreadPoolExecutor(7) as ex:
    out = dict(zip(cases, ex.map(raw, cases.values())))
for k, v in out.items(): print(f"{k:22s} {v}")
