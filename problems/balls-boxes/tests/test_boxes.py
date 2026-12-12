import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import boxes as B  # noqa: E402
import cpprun  # noqa: E402


def test_blind_is_optimal():
    for T in (2, 4, 10, 30, 100):
        assert abs(B.optimal(T) - B.blind(T // 2, T // 2)) < 1e-9      # 看着盒子决定也赢不了“先放后取”
        assert abs(B.blind(T // 2, T // 2) - B.formula(T)) < 1e-9
    assert abs(B.formula(100) - 46.0205381306) < 1e-9


def test_followups():
    assert abs(B.m_boxes_exact(50, 2) - B.formula(100)) < 1e-9          # m = 2 就是主问题
    assert abs(B.m_boxes_exact(200, 5) - B.m_boxes_approx(200, 5)) < 0.05
    assert abs(B.walk_exact(60, 2) / B.walk_approx(60, 2) - 1) < 0.01
    assert abs(B.pq_exact(50, 0.5, 0.5) - B.formula(100)) < 1e-9


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "boxes.cpp"))
    out = subprocess.run([str(exe), "60", "40"], capture_output=True, text=True, check=True).stdout.split("\n")
    r = {l.split()[0]: float(l.split()[1]) for l in out if l}
    assert abs(r["dp"] - B.optimal(60)) < 1e-8 and abs(r["blind"] - B.blind(30, 30)) < 1e-8
    assert abs(r["walk2d"] - B.walk_exact(40, 2)) < 1e-8
