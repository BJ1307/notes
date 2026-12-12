import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))
import grid as G  # noqa: E402

RES = json.loads((CODE / "data" / "results.json").read_text())


def test_rules():
    g = G.place((0,) * 9, 0, 5)
    assert not G.legal(g, 1, 4) and G.legal(g, 1, 6) and G.legal(g, 4, 3)      # 中心和左上不同行不同列
    full = (1, 3, 4, 2, 4, 8, 7, 8, 9)
    assert G.score(full) == 121


def test_small_dp_matches_cpp():
    assert abs(G.solve_small(5, 2)[0] - RES["small_5x2"]) < 1e-6
    assert abs(G.solve_small(5, 2)[0] - 28.257981) < 1e-6
    assert abs(G.solve_small(5, 2, -1)[0] - 0.006984) < 1e-6


def test_cached_results():
    P = RES["policies"]
    assert abs(RES["EV_max"] - 55.427588) < 1e-5 and RES["EV_min"] < 0.2 and RES["states"] == 1384636
    evs = [P[k]["ev"] for k in ("optimal", "cover", "lookahead", "band", "diagfirst", "random")]
    assert evs == sorted(evs, reverse=True)
    for k, p in P.items():
        assert abs(sum(p["hist"].values()) - 1) < 1e-9
        assert abs(sum(int(a) * b for a, b in p["hist"].items()) - p["ev"]) < 1e-6
        assert abs(sum(pl * sl for pl, sl in zip(p["pline"], p["sline"])) - p["ev"]) < 1e-3     # 期望按线拆开
    d = P["diagfirst"]
    assert 0.7 < d["pline"][6] < 0.8 and 0.6 < d["pline"][7] < 0.7                           # 对角线不是一定能填满
    assert RES["first"]["1"] == 0 and RES["first"]["10"] == 8 and RES["first"]["2"] == 1


@pytest.mark.parametrize("policy", ["cover", "band", "diagfirst"])
def test_python_policies_match_exact(policy):
    x = G.simulate(policy, 2500, seed=3)
    assert abs(x.mean() - RES["policies"][policy]["ev"]) < 4 * x.std() / np.sqrt(len(x))


def test_example_game_and_markets():
    ex = json.loads((CODE / "data" / "example.json").read_text())
    assert ex["score"] == G.score(tuple(ex["final"])) == 121
    assert G.market_pnl(39.6, 20, 30.2836) == pytest.approx(10 - 9.3164)
    each = G.ladder_pnl([20, 18, 2], 0, [0.0], [1.0])
    assert each.tolist() == [10, 9, 1]


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_cpp_small(tmp_path):
    exe = tmp_path / "g"
    subprocess.run(["g++", "-O2", "-std=c++17", str(CODE.parent / "cpp" / "grid_dp.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe), "5", "2"], capture_output=True, text=True, check=True).stdout
    assert "EV_max 28.257981" in out and "EV_min 0.006984" in out


def test_exam_script():
    out = subprocess.run([sys.executable, "exam.py"], cwd=CODE, capture_output=True, text=True, check=True).stdout
    mean = float(out.split("平均 ")[1].split(" ")[0])
    assert abs(mean - RES["policies"]["cover"]["ev"]) < 2.5
