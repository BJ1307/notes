import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import marble as M  # noqa: E402
import cpprun  # noqa: E402


def test_values_and_closed_forms():
    assert M.solve(99, False)[0] == 25 == M.ev_threshold(50)
    assert M.solve(99, True, "final")[0] == F(83, 2) == M.ev_blue_final()
    assert M.solve(99, True, "now")[0] == F(90584, 2525) == M.ev_blue_now()
    for n in range(1, 15):
        assert M.solve(n, False)[0] == M.ev_threshold(M.stop_threshold(n), n)
        assert M.solve(n, True, "final")[0] == M.ev_blue_final(n)
        assert M.solve(n, True, "now")[0] == M.ev_blue_now(n)
    _, go, _ = M.solve(99, True, "now")
    assert all(go(99 - g, 1, g, 1) for g in range(99))        # 蓝球出现前永远不停


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "marble.cpp"))
    for mode, exp in ((0, 25.0), (1, 41.5), (2, 90584 / 2525)):
        out = subprocess.run([str(exe), "99", str(mode)], capture_output=True, text=True, check=True).stdout
        assert abs(float(out) - exp) < 1e-6
