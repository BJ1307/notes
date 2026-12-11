"""Research helpers: run TPU programs headlessly, parse results, run sweeps in parallel.

    from tpulib import run, run_many, load_quotes
    r = run(program_text)          # -> Result(trades, messages, edge, fees, net, fills=[seq...], err)
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tools" / "tpu.mjs"
DATA = ROOT / "data"


@dataclass
class Result:
    trades: int = 0
    messages: int = 0
    edge: float = 0.0
    fees: float = 0.0
    net: float = 0.0
    fills: list = field(default_factory=list)
    err: str = ""
    raw: str = ""

    def __str__(self):
        e = f"  ERR: {self.err[:200]}" if self.err else ""
        return f"trades {self.trades:5d}  msgs {self.messages:5d}  edge {self.edge:11,.2f}  fees {self.fees:10,.2f}  net {self.net:11,.2f}{e}"


_SUM = re.compile(r"(\d+) trades, (\d+) messages\s+edge ([-\d,\.]+)\s+fees ([-\d,\.]+)\s+net ([-\d,\.]+)")


def _num(s):
    return float(s.replace(",", ""))


def run_file(path, *extra, timeout=600) -> Result:
    p = subprocess.run(["node", "--no-warnings", str(RUNNER), "run", str(path), *extra],
                       capture_output=True, text=True, timeout=timeout)
    out = p.stdout
    r = Result(raw=out)
    m = _SUM.search(out)
    if m:
        r.trades, r.messages = int(m.group(1)), int(m.group(2))
        r.edge, r.fees, r.net = _num(m.group(3)), _num(m.group(4)), _num(m.group(5))
        r.fills = [int(x) for x in out[: m.start()].split() if x.isdigit()]
    errs = [l for l in (p.stderr + out).splitlines() if "error" in l.lower()]
    r.err = "\n".join(errs)
    return r


def run(program: str, *extra, keep: str | None = None) -> Result:
    """Run program text. keep='name' also saves it to strategies/_scratch/name.tpu."""
    d = Path(tempfile.mkdtemp(prefix="tpu_"))
    f = d / "p.tpu"
    f.write_text(program)
    if keep:
        k = ROOT / "strategies" / "_scratch"
        k.mkdir(parents=True, exist_ok=True)
        (k / f"{keep}.tpu").write_text(program)
    try:
        return run_file(f, *extra)
    finally:
        f.unlink(missing_ok=True)
        d.rmdir()


def logs(program: str) -> str:
    d = Path(tempfile.mkdtemp(prefix="tpu_"))
    f = d / "p.tpu"
    f.write_text(program)
    p = subprocess.run(["node", "--no-warnings", str(RUNNER), "run", str(f), "--logs"], capture_output=True, text=True)
    f.unlink(); d.rmdir()
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:] + p.stdout[-2000:])
    return p.stdout


def run_many(programs: dict, workers: int = 7) -> dict:
    with ThreadPoolExecutor(workers) as ex:
        futs = {k: ex.submit(run, v) for k, v in programs.items()}
        return {k: f.result() for k, f in futs.items()}


def load_quotes():
    import pandas as pd
    q = pd.read_csv(DATA / "quotes.csv")
    return q


def schedule_program(sched: dict) -> str:
    """A program that emits sched[clock] on the output line at that clock (value registered one clock earlier)."""
    lines = ["if clock() == 0:"]
    for c, v in sorted(sched.items()):
        vv = f'"{v}"' if isinstance(v, str) else repr(v)
        lines.append(f"    put({c - 1}, {vv})")       # registered at c-1 -> on the line at c
    if len(lines) == 1:
        lines.append('    put(-5, 0)')
    lines += ['if get(clock(), "_none") == "_none":', "    idle", "else:", "    data(get(clock()))"]
    return "\n".join(lines) + "\n"


def order_fields(sym, side, qty, price):
    return [6, "order", sym, side, qty, price]


def schedule_orders(orders, gaps=None):
    """orders: list of (completion_clock, sym, side, qty, price). Fields go out on 6 consecutive clocks ending at completion."""
    sched = {}
    for comp, sym, side, qty, price in orders:
        for j, v in enumerate(order_fields(sym, side, qty, price)):
            c = comp - 5 + j
            if c in sched:
                raise ValueError(f"overlap at clock {c}")
            sched[c] = v
    return sched
