"""第 4 题数据管线的真实依赖图，以及每一步自己花多少时间（依赖都已缓存时，只算这一步本身）。
结果写到 ../results/pipeline_costs.csv，讲义里拿来做"并行最少要多久、关键路径是哪条"的例子。

运行：python pipeline_costs.py   （需要第 4 题的缓存已经建好）
"""
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lob-code-test" / "code"))
import data  # noqa: E402
import checks  # noqa: E402

DAYS = data.DAYS


def pipeline_deps():
    """节点名 → 它依赖的节点集合。每天一份的步骤带日期后缀。"""
    deps = {}
    for d in DAYS:
        s = d[-2:]
        deps[f"raw_{s}"] = set()
        for k in ["book", "events", "l3", "removals"]:
            deps[f"{k}_{s}"] = {f"raw_{s}"}
    deps["grid_tables"] = {f"events_{d[-2:]}" for d in DAYS}
    deps["trade_table"] = {f"l3_{d[-2:]}" for d in DAYS}
    deps["trade_join"] = {"trade_table"} | {f"l3_{d[-2:]}" for d in DAYS} | {f"raw_{d[-2:]}" for d in DAYS}
    deps["merged_trades"] = {f"l3_{d[-2:]}" for d in DAYS}
    deps["all_removals"] = {f"removals_{d[-2:]}" for d in DAYS}
    return deps


def timed(fn, *a):
    t0 = time.perf_counter()
    fn(*a)
    return time.perf_counter() - t0


if __name__ == "__main__":
    rows = []
    for d in DAYS:
        s = d[-2:]
        rows.append([f"raw_{s}", round(timed(data.raw, d), 2)])
        for k in ["book", "events", "l3", "removals"]:
            fn = getattr(data, k).__wrapped__            # 绕过缓存，真正跑一遍
            rows.append([f"{k}_{s}", round(timed(fn, d), 2)])
            print(rows[-1], flush=True)
    rows.append(["grid_tables", round(timed(data.grid_tables.__wrapped__), 2)]); print(rows[-1], flush=True)
    rows.append(["trade_table", round(timed(data.trade_table.__wrapped__), 2)]); print(rows[-1], flush=True)
    rows.append(["trade_join", round(timed(data.trade_table_with_join.__wrapped__), 2)]); print(rows[-1], flush=True)
    rows.append(["merged_trades", round(timed(checks.merged_trade_table), 2)]); print(rows[-1], flush=True)
    rows.append(["all_removals", round(timed(checks.all_removals), 2)]); print(rows[-1], flush=True)
    out = HERE.parent / "results" / "pipeline_costs.csv"
    with open(out, "w", newline="") as fh:
        csv.writer(fh).writerows([["节点", "秒"]] + rows)
    print("wrote", out)
