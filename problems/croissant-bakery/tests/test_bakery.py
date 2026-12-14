import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import bakery as B        # noqa: E402
import sim                # noqa: E402
import cpprun             # noqa: E402

RES = json.loads((ROOT / "code" / "data" / "results.json").read_text())
WC = json.loads((ROOT / "code" / "data" / "winners_curse.json").read_text())


def test_simulator_rules():
    w = sim.Bakery(0)
    rows = w.run(lambda s: (44, 28, 8, 50, 3.0, {"x": 1}), 30)
    assert all(r["sold"] <= 50 for r in rows)
    for r in rows:
        unit = 44 * r["flour_cost"] + 28 * r["butter_cost"] + 8 * r["sugar_cost"]
        assert abs(r["pnl"] - (3.0 * r["sold"] - unit * 50)) < 1e-9
    g = np.array([0.55, 0.35, 0.10]) * 95
    assert 1.6 < w.expected_demand(g, 2.6, True) / w.expected_demand(g, 2.6, False) < 1.75


def test_scan_finds_three_groups():
    w = sim.Bakery(0)
    grid = B.ratio_grid()
    rows = w.run(B.scheduled(B.ratio_plan(grid), 0, sim.START), B.weekdays_needed(len(grid), w))
    assert sum(r.get("phase") == "ratio" for r in rows) == len(grid)      # 每个比例都跑到了
    sold = [next(r["sold"] for r in rows if r.get("phase") == "ratio" and r["key"] == i) for i in range(len(grid))]
    cs = B.find_segments(grid, sold)
    assert len(cs) == 3
    for t in sim.TYPES:
        assert min(np.abs(np.array(c["ratio"]) - np.array(t["ratio"])).max() for c in cs) < 0.03


def test_fitted_curves_close_to_truth():
    segs = RES["world0"]["segs"]
    for s, t in zip(segs, sim.TYPES):
        assert abs(s["thr"][0] - t["thr"][0]) < 3.5
        assert abs(s["wtp"][0] - t["wtp"][0]) < 0.3


def test_exam_python_and_cpp_agree():
    py = subprocess.run([sys.executable, "bakery_exam.py"], cwd=ROOT / "code", capture_output=True, text=True, check=True).stdout
    exe = cpprun.compile_cpp(ROOT / "code" / "bakery_exam.cpp")
    cc = subprocess.run([str(exe)], cwd=ROOT / "code", capture_output=True, text=True, check=True).stdout
    # 拟合参数、候选、试做、烤的个数逐行对上
    for line in [l for l in cc.splitlines() if l.startswith("第 ")]:
        assert line in py
    assert "候选（利润, 类, 克, 价格, 需求）： [(203.9, 1, 111, 4.25, 63.8), (202.3, 0, 93, 2.5, 115.5)]" in py
    assert "候选 利润 203.9 类 1 111 克 4.25 元 需求 63.8" in cc and "候选 利润 202.3 类 0 93 克 2.50 元 需求 115.5" in cc
    assert "候选 0 试做平均 131.1" in cc and "候选 1 试做平均 209.5" in cc
    import re
    py_n = re.findall(r"平日烤 (\d+)，周末烤 (\d+)", py)
    cc_n = re.findall(r"烤 (\d+)", cc)
    assert [x for pair in py_n for x in pair] == cc_n


def test_extension_hand_formula():
    import extensions as E
    from scipy.stats import norm
    from scipy.integrate import quad
    lam, p, c = 124.0, 2.60, 0.76
    s = np.sqrt(0.5 * lam)
    def profit(n):                     # 正态需求下的期望利润，数值积分
        f = lambda d: (p * min(d, n) - c * n) * norm.pdf(d, lam, s)
        return quad(f, lam - 10 * s, lam + 10 * s, points=[n], limit=200)[0]
    n_star = lam + norm.ppf(1 - c / p) * s
    assert abs((profit(n_star) - profit(lam)) - E.hand_gap(lam)) < 1e-6

def test_newsvendor_critical_ratio():
    from scipy.stats import norm
    lam, p, c = 120.0, 2.6, 0.77
    n = B.newsvendor(lam, p, c)
    q = 1 - c / p
    assert norm.cdf((n - lam) / np.sqrt(lam)) >= q > norm.cdf((n - 1 - lam) / np.sqrt(lam))
    assert B.newsvendor(100, 1.0, 1.2) == 0                      # 成本比价格高：不烤


def test_results_close_to_oracle():
    assert RES["world0"]["exploit_mean_expected"] > 0.98 * RES["oracle"]["exploit_mean_expected"]
    assert RES["world0"]["total"] > 0.97 * RES["oracle"]["total"]
    assert RES["naive"]["total"] < 0.6 * RES["oracle"]["total"]
    assert np.mean([o["fit"] for o in WC]) > np.mean([o["raw"] for o in WC]) + 5
    assert np.mean([o["raw_claim"] - o["raw"] for o in WC]) > 8                     # 直接挑最大：自己以为的比真实的高
