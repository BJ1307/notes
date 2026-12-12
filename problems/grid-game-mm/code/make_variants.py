"""跑 C++ 引擎，把各种变体的结果存到 data/variants.json。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
import cpprun  # noqa: E402
import variants as VA  # noqa: E402

MODES = ["base", "count", "diaginc", "antiinc", "diaginc,antiinc", "norepeat", "nodiag", "touch", "touch,nodiag",
         "two", "twoonce", "count,two", "guardmain", "guardanti"]


def main():
    exe = cpprun.compile_cpp(Path(__file__).resolve().parents[1] / "cpp" / "variants.cpp")
    out = {}
    for m in MODES:
        d = VA.run_cpp(exe, m)
        out[m] = dict(ev=float(d["ev"]), states=int(d["states"]))
        if "ev_without" in d:
            out[m]["ev_without"] = float(d["ev_without"])
    d = VA.run_cpp(exe, "base,dist")
    out["dist"] = {int(a): float(b) for a, b in (x.split(":") for x in d["hist"])}
    out["cellmean"] = [float(x) for x in d["cellmean"]]
    out["cellp"] = [float(x) for x in d["cellp"]]
    d = VA.run_cpp(exe, "twoonce,usage")                      # 一次性的“翻两张”在第几步用掉
    out["twoonce"]["usage"] = [float(x) for x in d["usage"]]
    out["twoonce"]["never"] = float(d["never"])
    for g in ("guardmain", "guardanti"):                      # 保证一条对角线：分数的分布
        d = VA.run_cpp(exe, g + ",dist")
        out[g]["dist"] = {int(a): float(b) for a, b in (x.split(":") for x in d["hist"])}
    d = VA.run_cpp(exe, "base,boards", 10, 4, 200000)
    out["boards"] = {k: float(d[k]) for k in ("boards_ev", "boards_sd", "boards_cards", "boards_bothfull")}
    Path(__file__).resolve().parent.joinpath("data", "variants.json").write_text(json.dumps(out, ensure_ascii=False))
    return out


if __name__ == "__main__":
    r = main()
    for k, v in r.items():
        if k not in ("dist", "cellmean", "cellp"):
            print(k, v)
