import sys
from math import e, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import busstops as B  # noqa: E402


def test_formulas():
    assert abs(B.remaining_B(0) - 0.8) < 1e-12
    t = B.switch_time_expected()
    assert abs(B.remaining_B(t) - B.remaining_A(t)) < 1e-12
    assert abs(B.wait_then_switch_value() - (0.425 + 0.15 * sqrt(e))) < 1e-12
    assert all(B.hazard_B(x / 100) > B.hazard_A(x / 100) for x in range(100))   # 1 小时以前 B 的风险率总是更大
    for x in range(100):                                                         # 风险率的闭式 0.85/(1 − 0.85t)
        t = x / 100
        assert abs(B.hazard_B(t) - 0.85 / (1 - 0.85 * t)) < 1e-12


def test_simulation():
    assert abs(B.simulate("B", M=40000) - 0.8) < 0.02
    assert abs(B.simulate("tau", tau=1.0, M=40000) - B.wait_then_switch_value()) < 0.01


def test_extensions():
    thr, rows = B.prior_threshold()
    assert abs(thr - 1 / 3) < 1e-12
    for q, p, mb, ma in rows:
        assert (mb < ma) == (q > 1 / 3 + 1e-12) or abs(q - 1 / 3) < 1e-12
    assert abs(B.crossing_time_residual() - 6 / 17) < 1e-9
    assert abs(B.simulate_residual("A", M=40000) - 2 / 3) < 0.01
    assert B.simulate_residual("hazard", M=40000) < B.simulate_residual("A", M=40000)
