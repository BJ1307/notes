import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_frogs as F


def test_one_frog():
    q = F.longest_run_pmf(100, 0.5)
    assert abs(q.sum() - 1) < 1e-12 and q.argmax() == 5
    assert abs(F.e_longest(100) - 5.9918) < 1e-3
    assert abs(F.e_longest(4) - (0 * 1 + 1 * 7 + 2 * 5 + 3 * 2 + 4 * 1) / 16) < 1e-12   # 4 次：手算分布


def test_three_frogs():
    split, val = F.best_static_split()
    assert split == (33, 33, 34) and abs(val - 13.309) < 1e-2
    mx, sm = F.three_frogs(F.pol_gap, T=20000)
    assert abs(mx - 5.99) < 0.05 and abs(sm - 14.37) < 0.06


def test_posteriors():
    assert F.successes_to_reach(0.9, "u") == 8 and F.successes_to_reach(0.9, "n") == 16
    assert F.tail_prob(0.9, "n") < 0.02 < 0.1 == round(F.tail_prob(0.9, "u"), 12)


def test_dp_and_followup():
    a, b = F.dp_three_sum(30, cap=10), F.dp_three_sum(30, cap=13)
    assert 0 <= b - a < 0.01
    pu, au = F.p_fresh_better(8, "u")
    pn, an = F.p_fresh_better(16, "n")
    assert abs(pu - 0.1) < 1e-3 and pn < 0.03 and an < au


def test_marginal_jump_value_and_pseudo_counts():
    import math
    for n in (50, 100, 200, 400):
        d = F.e_longest(n + 1) - F.e_longest(n)
        assert abs(d * n * math.log(2) - 1) < 0.05
    for a in (1, 2, 3, 5):
        k = 0
        while (a + k) / (2 * a + k) < 0.9 - 1e-12:
            k += 1
        assert k == 8 * a
    assert F.successes_to_reach(0.9, "n") == 16
