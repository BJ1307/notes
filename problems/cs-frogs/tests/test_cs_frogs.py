import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_frogs as F
import cpprun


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


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_frogs.cpp"))
    out = subprocess.run([str(exe), "100", "12"], capture_output=True, text=True, check=True).stdout
    assert abs(float(out.split("=")[1].split("（")[0]) - 14.358) < 2e-3
