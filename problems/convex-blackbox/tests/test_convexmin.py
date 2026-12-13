import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import convexmin as C  # noqa: E402
import convexmin_exam as E  # noqa: E402


def test_exam_methods():
    assert abs(E.golden(C.F1, -2, 3) - C.X1) < 1e-7
    assert abs(E.newton(C.DF1, C.D2F1, 1.0) - C.X1) < 1e-12
    x = E.gradient_descent(C.f2, C.g2, np.array([-1.0, 1.0]))
    assert np.linalg.norm(x - C.X2) < 1e-6
    assert abs(E.golden(C.FK, -2, 3) - 0.3) < 1e-7


def test_one_d_traces_converge():
    assert abs(C.golden_trace(C.F1, -2, 3, 60)[0][-1] - C.X1) < 1e-7
    assert abs(C.bisect_deriv_trace(C.DF1, -2, 3, 60)[-1] - C.X1) < 1e-12
    assert abs(C.parabolic_trace(C.F1, -2, 3, 30)[-1] - C.X1) < 1e-7
    assert abs(C.secant_trace(C.DF1, 1.0, 0.9)[-1] - C.X1) < 1e-12


def test_nd_methods():
    x0 = np.array([-1.0, 1.0])
    assert np.linalg.norm(C.newton_nd(C.f2, C.g2, C.h2, x0, 10)[-1] - C.X2) < 1e-10
    assert np.linalg.norm(C.bfgs(C.f2, C.g2, x0, 50)[-1] - C.X2) < 1e-8
    assert np.linalg.norm(C.g2(C.X2)) < 1e-12


def test_kink():
    xs = C.prox_grad_trace(2.0, 5); assert abs(xs[-1] - 0.3) < 1e-12
    xs = C.newton_on_kink(2.0, 6); assert all(abs(abs(x) - 1) < 1e-12 for x in xs[1:])
    _, best = C.subgradient_trace(2.0, 2000); assert best[-1] - C.FK(0.3) < 1e-3
    assert abs(C.smoothed_newton(2.0)[-1] - 0.3) < 1e-4
