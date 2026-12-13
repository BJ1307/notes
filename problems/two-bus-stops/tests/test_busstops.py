import subprocess
import sys
from math import e, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import busstops as B  # noqa: E402
import cpprun  # noqa: E402


def test_formulas():
    assert abs(B.remaining_B(0) - 0.8) < 1e-12
    t = B.switch_time_expected()
    assert abs(B.remaining_B(t) - B.remaining_A(t)) < 1e-12
    assert abs(B.wait_then_switch_value() - (0.425 + 0.15 * sqrt(e))) < 1e-12
    assert all(B.hazard_B(x / 100) > B.hazard_A(x / 100) for x in range(100))   # 1 小时以前 B 的风险率总是更大


def test_cpp_and_sim():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "busstops.cpp"))
    out = subprocess.run([str(exe), "1", "0.5714285714"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert abs(float(out[0].split()[1]) - B.wait_then_switch_value()) < 3e-3
    assert abs(B.simulate("B", M=40000) - 0.8) < 0.02
