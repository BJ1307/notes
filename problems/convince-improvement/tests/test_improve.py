import sys
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import improve as I  # noqa: E402


def test_paired_beats_unpaired_and_formula():
    pp, pu = I.power_paired_vs_unpaired(126, 0.5, 10.0, 2.0, 2000, 1)
    assert abs(pp - 0.80) < 0.04 and pu < 0.01                     # 126 天正好约 80% 检验力
    assert round(I.days_needed(0.5, 2.0)) == 126
    assert round(I.days_needed(0.5, sqrt(2) * 10.0)) == 6279
    from scipy.stats import ttest_rel
    a, b = I.pnl_pair(250, 1.0, 10.0, 0.5, 2.0, 5)
    assert abs(I.paired_t(a, b)[0] - ttest_rel(b[0], a[0]).statistic) < 1e-10


def test_selection_bias_and_holdout():
    mx = I.max_of_noise(100, 250, 300, 2)
    assert abs(mx.mean() - I.expected_max_normal(100)) < 0.1 and np.mean(mx > 1.96) > 0.85
    ins, out, _ = I.select_then_holdout(50, 250, 250, 0.0, 2000, 3)
    assert ins > 0.12 and abs(out) < 0.01                          # 无真改进：样本内好看，留出期归零
    ins, out, hit = I.select_then_holdout(50, 250, 250, 0.2, 2000, 3)
    assert out > 0.12 and hit > 0.7


def test_bootstrap_ci_covers():
    a, b = I.pnl_pair(250, 1.0, 10.0, 0.5, 2.0, 5)
    lo, hi = I.block_bootstrap_ci((b - a)[0], 10, 2000, 6)
    assert lo < 0.5 < hi and lo > 0


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "improve.cpp"))
    out = cpprun.run(exe, "power 100 0.5 10 2 2000 1\n").split()
    pp, pu = I.power_paired_vs_unpaired(100, 0.5, 10.0, 2.0, 2000, 1)
    assert abs(float(out[2]) - pp) < 1e-4 and abs(float(out[4]) - pu) < 1e-4
    out = cpprun.run(exe, "maxnoise 100 250 300 2\n").split()
    mx = I.max_of_noise(100, 250, 300, 2)
    assert abs(float(out[2]) - mx.mean()) < 1e-4 and abs(float(out[4]) - np.mean(mx > 1.96)) < 1e-4
