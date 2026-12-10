import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import r2eval as E  # noqa: E402


def test_patterns():
    a0, a50 = E.noise_regressors(100, 0, 100, 1), E.noise_regressors(100, 50, 100, 1)
    assert a50[0] > a0[0] + 0.3 and abs(a50[1] - a0[1]) < 0.05 and a50[2] < -0.5
    (b1, r1, _), (b2, r2, _) = E.range_restriction(4000, 2)
    assert abs(b1 - 1) < 0.1 and abs(b2 - 1) < 0.2 and r2 < r1 / 3
    lr, lt, dr, dt = E.spurious(300, 200, 3)
    assert lt > 0.6 and dt < 0.1 and lr > 10 * dr
    sim, th = E.timing_sharpe(0.1, 252 * 40, 4)
    assert abs(sim - th) < 0.4
    r0, r1 = E.outlier_effect(50, 5)
    assert r1 > r0 + 0.3


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "r2eval.cpp"))
    for k in (0, 10):
        out = cpprun.run(exe, f"noise 100 {k} 50 1\n").split()
        ref = E.noise_regressors(100, k, 50, 1)
        assert np.allclose([float(out[4]), float(out[6]), float(out[8])], ref, atol=1e-6)
    out = cpprun.run(exe, "spurious 300 100 3\n").split()
    assert np.allclose([float(out[i]) for i in (2, 4, 6, 8)], E.spurious(300, 100, 3), atol=1e-6)
    out = cpprun.run(exe, "timing 0.1 5040 4\n").split()
    assert abs(float(out[2]) - E.timing_sharpe(0.1, 5040, 4)[0]) < 1e-5
