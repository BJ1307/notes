import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import variants as VA  # noqa: E402
import cpprun  # noqa: E402

D = VA.load()


@pytest.fixture(scope="module")
def exe():
    return cpprun.compile_cpp(ROOT / "cpp" / "variants.cpp")


@pytest.mark.parametrize("mode", ["base", "count", "antiinc", "norepeat", "touch,nodiag", "two", "twoonce", "guardmain", "guardanti"])
def test_cpp_matches_python_on_small_deck(exe, mode):
    py = VA.solve(mode, 5, 2)
    cpp = float(VA.run_cpp(exe, mode, 5, 2)["ev"])
    assert abs(py - cpp) < 1e-6


def test_saved_results_are_consistent():
    assert abs(D["base"]["ev"] - 55.427588) < 1e-6
    assert abs(D["twoonce"]["ev_without"] - D["base"]["ev"]) < 1e-9
    assert D["twoonce"]["ev"] > D["base"]["ev"] and D["two"]["ev"] > D["twoonce"]["ev"]
    assert abs(sum(D["twoonce"]["usage"]) + D["twoonce"]["never"] - 1) < 1e-4
    hist = {int(k): v for k, v in D["dist"].items()}
    assert abs(sum(hist.values()) - 1) < 1e-6 and abs(sum(k * v for k, v in hist.items()) - D["base"]["ev"]) < 1e-3
    for g in ("guardmain", "guardanti"):
        h = {int(k): v for k, v in D[g]["dist"].items()}
        assert min(h) >= 3 and abs(sum(k * v for k, v in h.items()) - D[g]["ev"]) < 1e-3   # 一定有一条线
    # 转置对称：上边和左边、右边和下边的平均点数几乎一样
    m = D["cellmean"]
    assert abs(m[1] - m[3]) < 0.1 and abs(m[5] - m[7]) < 0.1


def test_paper_accounts():
    c, ev = VA.who_plays_centre(45.75, 55.43, 10)
    assert abs(c - 50.59) < 1e-9 and abs(ev - (10 - 4.84)) < 1e-9
    before, after = VA.learn_side_gain(1.0)
    assert abs(before - 0.7979) < 1e-3 and 0.47 < after < 0.49
    hist = {int(k): v for k, v in D["dist"].items()}
    short, long_ = VA.insurance(hist, 60.59, 40.59, 50)
    assert long_ == 0 and short > 1                                  # 多头最多亏 40.59，cap 50 永远赔不到
    # 第 11 问的手算：连乘再相加约 6.12；第 5 问：27 到 12 合计约 29.5
    alive, cards = 1.0, 3.0
    for f in (0.97, 0.90, 0.75, 0.60, 0.45, 0.30):
        alive *= f
        cards += alive
    assert abs(cards - 6.12) < 0.01
    gap = (55.43 - 45.75) / 2
    assert abs(sum(w / 2 - gap for w in (27, 24, 21, 18, 15, 12)) - 29.46) < 0.02


def test_extensions():
    from math import sqrt, pi
    hist = {int(k): v for k, v in D["dist"].items()}
    ask = 50.59 + 10
    g = [VA.insurance(hist, ask, ask - 20, c)[0] for c in range(0, 130, 10)]
    assert all(a >= b for a, b in zip(g, g[1:]))                      # 赔付随封顶递减
    assert all(g[i] - 2 * g[i + 1] + g[i + 2] >= -1e-9 for i in range(len(g) - 2))   # 凸
    assert VA.insurance(hist, ask, ask - 20, 50)[0] > 1 and VA.insurance(hist, ask, ask - 20, 20)[0] > 3
    thr = 4.84 + 5 * sqrt(2 / pi)                                     # 中心误差 s = 5 时的门槛
    assert 8.8 < thr < 8.9 and [w for w in (27, 24, 21, 18, 15, 12) if w / 2 > thr] == [27, 24, 21, 18]
