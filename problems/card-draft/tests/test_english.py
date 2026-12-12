import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import english as E  # noqa: E402
import cpprun  # noqa: E402


def test_dp_without_bonus_is_question_one():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "english.cpp"))
    ev, s, _ = E.run_dist(exe, (9, 9, 9), 2000, 3)                  # 9 = 空白：不选奖励卡就是第 1 问
    assert abs(ev - 150 / 7) < 1e-5 and abs(s.mean() - 150 / 7) < 4 * s.std() / np.sqrt(len(s))


def test_best_triple_and_python_scoring_agree():
    d = np.load(HERE.parent / "code" / "english.npz")
    assert tuple(d["triples"][0]) == (1, 3, 7) and abs(float(d["best_ev"]) - 53.6335) < 1e-3
    s, k = d["best_s"][:3000], d["best_k"][:3000]
    for sc, mask in zip(s, k):                                     # Python 的计分和 C++ 一致
        nums = [c for c in range(15) if mask >> c & 1]
        assert sum(c % 5 + 1 for c in nums) + sum(E.bonus(b, nums) for b in (1, 3, 7)) == sc
    assert abs(s.mean() - float(d["best_ev"])) < 4 * s.std() / np.sqrt(len(s))


def test_deck_policies_order():
    d = np.load(HERE.parent / "code" / "english.npz")
    m = {p: d["deck_" + p].mean() for p in ("greedy", "roll", "roll2", "roll3", "clair")}
    assert m["greedy"] < m["roll"] < m["roll2"] < m["clair"] and m["roll3"] < m["clair"]
