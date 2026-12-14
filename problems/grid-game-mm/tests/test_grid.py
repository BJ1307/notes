import json
import random
import shutil
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))
import grid as G  # noqa: E402

RES = json.loads((CODE / "data" / "results.json").read_text())
P = RES["policies"]


def test_rules_and_windows():
    g = G.place((0,) * 9, 0, 5)
    assert G.legal_cells(g, 3) == [4, 5, 7, 8]                       # 2.2 节左图
    g = (5, 0, 0, 0, 3, 0, 0, 0, 0)
    assert G.window(g, 1) is None and G.window(g, 3) is None          # 死格
    assert G.window((2, 0, 5, 0, 5, 0, 0, 0, 0), 1) == (3, 4)         # 被夹住
    full = (1, 3, 5, 3, 5, 8, 5, 8, 10)
    assert G.score(full) == 127 == 2 * sum(full) + 16 + 15


def test_first_three_cards_always_fit():
    rng = random.Random(0)
    for _ in range(3000):
        g = (0,) * 9
        for _ in range(2):
            v = rng.randint(1, 10)
            g = G.place(g, rng.choice(G.legal_cells(g, v)), v)
        assert all(G.legal_cells(g, v) for v in range(1, 11))


def test_random_holes_formula():
    assert [round(8 * comb(6, e) / comb(9, e), 3) for e in range(1, 4)] == [5.333, 3.333, 1.905]


def test_cpp_matches_python_on_small_deck():
    for k, v in RES["small_5x2"].items():
        assert abs(G.evaluate_small(k, 5, 2) - v) < 1e-6


def test_cached_results():
    evs = [P[k]["ev"] for k in ("paper", "lookahead", "band", "diagfirst", "random")]
    assert evs == sorted(evs, reverse=True) and abs(evs[0] - 45.75) < 0.01
    for p in P.values():
        assert abs(sum(p["hist"].values()) - 1) < 1e-9 and abs(sum(p["endp"]) - 1) < 1e-5
        assert abs(sum(pl * sl for pl, sl in zip(p["pline"], p["sline"])) - p["ev"]) < 1e-3      # 期望按线拆开
    d = P["diagfirst"]
    assert 0.7 < d["pline"][6] < 0.8 and 0.6 < d["pline"][7] < 0.7


def test_worked_deal():
    d = G.deck()
    random.Random(13).shuffle(d)
    g = (0,) * 9
    for v in d[:2]:
        g = G.place(g, G.choose("paper", g, v), v)
    rows = {r["name"]: r for r in G.explain(g, 4)}                    # 第 3 张 4：上中 51.3 对 左中 51.0
    assert round(rows["上中"]["total"], 1) == 51.3 and round(rows["左中"]["total"], 1) == 51.0
    assert G.play("paper", d)[1] == 63 and G.play("diagfirst", d)[1] == 32


@pytest.mark.parametrize("policy", ["paper", "band", "diagfirst"])
def test_python_policies_match_exact(policy):
    x = G.simulate(policy, 2500, seed=3)
    assert abs(x.mean() - P[policy]["ev"]) < 4 * x.std() / np.sqrt(len(x))


def test_markets():
    assert G.market_pnl(40, 20, 33) == 3
    mus = np.linspace(-6, 6, 1201)
    each = G.ladder_pnl(np.arange(20, 0, -2), 0, mus, np.full(len(mus), 1 / len(mus)))
    assert abs(each[:7].sum() - 28) < 0.05 and abs(each[7]) < 0.05


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_cpp_small(tmp_path):
    exe = tmp_path / "g"
    subprocess.run(["g++", "-O2", "-std=c++17", str(CODE.parent / "cpp" / "grid_dp.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe), "5", "2"], capture_output=True, text=True, check=True).stdout
    assert f"policy paper ev {RES['small_5x2']['paper']:.6f}" in out


def test_extensions():
    pl, sl = P["paper"]["pline"], P["paper"]["sline"]
    contrib = [p * v for p, v in zip(pl, sl)]
    assert abs(sum(contrib) - P["paper"]["ev"]) < 1e-3                     # 按线拆开加回去等于期望
    assert 0.65 < sum(contrib[:6]) / sum(contrib) < 0.75                   # 去掉对角线约七成
    import numpy as np
    h = P["paper"]["hist"]; sc = np.array([int(k) for k in h]); pr = np.array(list(h.values()))
    pnl7 = 7 * 42 + 49 - 7 * sc
    m = (pr * pnl7).sum(); sd = np.sqrt((pr * (pnl7 - m) ** 2).sum())
    assert abs(m - (343 - 7 * P["paper"]["ev"])) < 1e-4 and abs(sd - 7 * P["paper"]["sd"]) < 0.1
