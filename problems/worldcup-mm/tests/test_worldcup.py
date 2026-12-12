import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import worldcup as W  # noqa: E402
import cpprun  # noqa: E402


def test_values_match_hand_and_cpp():
    v = W.values()
    hand = {"Mexico": 62.5 + 20 + 10 / 3, "South Korea": 2 / 3 * 62.5 + 10 + 10 / 3, "Czechia": 62.5 / 12 + 10 / 3,
            "South Africa": 62.5 / 4 + 10 / 3, "Canada": 62.5 + 10 + 10 / 3, "Switzerland": 62.5 + 10 + 10 / 3,
            "Bosnia": 10 / 3, "Qatar": 10 / 3}
    assert all(abs(v[t] - hand[t]) < 1e-9 for t in W.TEAMS)
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "worldcup.cpp"))
    out = subprocess.run([str(exe), "0.44"], capture_output=True, text=True, check=True).stdout
    vb = W.values({"Mexico": 0.44, "Canada": 0.44})
    for line in out.strip().splitlines()[:8]:
        name, x = line.rsplit(" ", 1)
        assert abs(vb[name.strip()] - float(x)) < 1e-3


def test_portfolio_bounds_and_sum():
    for r in (None, {"Mexico": 0.44, "Canada": 0.44}, {"Qatar": -1.0, "Switzerland": 0.3}):
        tot = [sum(pay.values()) for _, pay, *_ in W.scenarios(r)]
        assert min(tot) == 300 and max(tot) == 340                  # 名次 250 + 已赢 50 + 最后一轮 0..40
        assert abs(sum(W.values(r).values()) - 980 / 3) < 1e-9       # 平局概率固定 1/3 时，总和不随实力变
    pp = W.place_probs()
    assert all(abs(pp[t].sum() - 1) < 1e-12 for t in W.TEAMS)


def test_host_boost_matches_friendly_quotes():
    d = W.host_boost()
    v = W.values({"Mexico": d, "Canada": d})
    assert abs(v["Mexico"] + v["Canada"] - 174.5) < 1e-6 and 54 < v["South Korea"] + v["Qatar"] < 55.5
