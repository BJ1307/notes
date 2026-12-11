import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import robusthp as R  # noqa: E402


def test_robust_closed_form():
    g, Rv, params = R.landscape(5, 0.02)
    fine = np.linspace(-0.2, 1.2, 14001)
    d = 0.02 * np.random.default_rng(0).standard_normal(200000)
    i = 120
    mc = np.mean(sum(R.bump(R.THETA[i] + d, *p) for p in params))
    assert abs(mc - Rv[i]) < 3e-3


def test_smoothing_beats_raw_and_nested_tracks_tau():
    rows = {k: (m, se, sp) for k, m, se, sp in R.evaluate(
        {k: R.METHODS[k] for k in ("直接取最大", "平滑 h=0.02", "平滑 h=0.16", "嵌套验证选 h")}, reps=80)}
    assert rows["直接取最大"][0] > 10 * rows["平滑 h=0.02"][0]
    assert rows["直接取最大"][2] > 0.5 and rows["平滑 h=0.02"][2] == 0
    assert rows["平滑 h=0.16"][0] > rows["平滑 h=0.02"][0]
    assert rows["嵌套验证选 h"][0] < 3 * rows["平滑 h=0.02"][0] + 1e-3
    opt = R.noise_only(100)
    assert opt[0] > 0.2 and abs(opt[3]) < 0.1


def test_cpp_matches(tmp_path):
    exe = tmp_path / "rhp"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE.parent / "code" / "robusthp.cpp"), "-o", str(exe)], check=True)
    hs = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
    for seed in (3, 7):
        g, Rv, p = R.landscape(seed)
        f1, f2 = R.observe(g, 0.08, 10000 + seed)
        inp = f"{R.G} 0.02 {len(hs)} " + " ".join(map(str, hs)) + "\n"
        inp += " ".join(f"{v:.17g}" for v in f1) + "\n" + " ".join(f"{v:.17g}" for v in f2) + "\n"
        out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.splitlines()
        f = (f1 + f2) / 2
        assert int(out[0].split()[1]) == R.select_raw(f)
        assert [int(l.split()[-1]) for l in out[1:-1]] == [R.select_smooth(f, h) for h in hs]
        i, h_star, _ = R.select_nested(f1, f2, hs, 0.02)
        assert int(out[-1].split()[-1]) == i and abs(float(out[-1].split()[2]) - h_star) < 1e-12
