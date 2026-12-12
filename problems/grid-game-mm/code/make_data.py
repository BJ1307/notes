"""编译并运行 C++，把几种摆法的精确结果存进 data/results.json（约 5 秒），给“事后用电脑核对”那一节用。"""
import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "cpp" / "grid_dp.cpp"


def run_cpp(nv=10, copies=4):
    exe = Path(tempfile.gettempdir()) / "grid_dp_build"
    subprocess.run(["g++", "-O2", "-std=c++17", str(SRC), "-o", str(exe)], check=True)
    return subprocess.run([str(exe), str(nv), str(copies)], capture_output=True, text=True, check=True).stdout


def parse(out):
    res = {}
    for line in out.splitlines():
        t = line.split()
        if t[0] == "policy":
            res[t[1]] = dict(ev=float(t[3]), sd=float(t[5]))
        elif t[0] in ("pline", "sline", "endp", "endlines", "endscore", "cellp"):
            res[t[1]][t[0]] = [float(x) for x in t[2:]]
        elif t[0] == "hist":
            res[t[1]]["hist"] = {int(a): float(b) for a, b in (x.split(":") for x in t[2:])}
    return res


if __name__ == "__main__":
    res = dict(policies=parse(run_cpp()), small_5x2={k: v["ev"] for k, v in parse(run_cpp(5, 2)).items()})
    (HERE / "data" / "results.json").write_text(json.dumps(res))
    print({k: round(v["ev"], 2) for k, v in res["policies"].items()})
