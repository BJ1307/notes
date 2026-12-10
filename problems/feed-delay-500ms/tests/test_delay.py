import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import delay as D  # noqa: E402


def test_alpha_and_stale_match_theory():
    for tau, tol in ((100, 0.03), (1000, 0.02)):
        sim, th = D.alpha_retained(tau, D.DELAY, 400_000, 1)
        assert abs(sim - th) < tol
    for h in (0.0, 0.25, 0.5):
        f, l = D.stale_quotes(1_000_000, 0.065, h, D.DELAY, 2)
        ft, lt = D.stale_quotes_theory(0.065, h, D.DELAY)
        assert abs(f - ft) < 0.01 and abs(l - lt) / lt < 0.02


def test_delay_estimate_and_nowcast():
    x, y, _ = D.make_feeds(200_000, D.DELAY, 0, 3)
    k, c = D.estimate_delay(x, y, 100)
    assert k == 50 and c[50] > 0.9
    x, y, dt = D.make_feeds(200_000, D.DELAY, 5, 5)
    k, c = D.estimate_delay(x, y, 100)
    assert abs(k - 50) <= 3 and c.max() < 0.2
    nv, fx = D.nowcast(200_000, 0.8, D.DELAY, 4)
    assert abs(nv / D.DELAY - 1) < 0.05 and abs(fx / nv - (1 - 0.8 ** 2)) < 0.03


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "delay.cpp"))
    out = cpprun.run(exe, "alpha 100 50 400000 1\n").split()
    assert abs(float(out[2]) - D.alpha_retained(100, 50, 400_000, 1)[0]) < 1e-4
    out = cpprun.run(exe, "stale 1000000 0.065 0.25 50 2\n").split()
    f, l = D.stale_quotes(1_000_000, 0.065, 0.25, 50, 2)
    assert abs(float(out[2]) - f) < 1e-6 and abs(float(out[4]) - l) < 1e-6
    out = cpprun.run(exe, "xcorr 200000 50 5 5 100\n").split()
    x, y, _ = D.make_feeds(200_000, 50, 5, 5)
    k, c = D.estimate_delay(x, y, 100)
    assert int(out[2]) == k and abs(float(out[6].split("=")[1]) - c[50]) < 1e-4
    out = cpprun.run(exe, "nowcast 200000 0.8 50 4\n").split()
    nv, fx = D.nowcast(200_000, 0.8, 50, 4)
    assert abs(float(out[2]) - nv) < 1e-3 and abs(float(out[4]) - fx) < 1e-3
