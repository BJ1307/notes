import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import bonus as B  # noqa: E402
import cpprun  # noqa: E402


def test_bold_is_optimal():
    for g, val in ((1, 1044.0), (2, 1045.0)):
        assert abs(B.bold_value(g)[0] - val) < 1e-9
        v, first, curve = B.dp(g, unit=50)
        assert abs(v - val) < 1e-9 and first == 1200
        assert all(curve[x] <= val + 1e-9 for x in curve)


def test_cpp_matches():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "bonus.cpp")
    for g, val in ((1, 1044.0), (2, 1045.0)):
        out = subprocess.run([str(exe), str(g)], capture_output=True, text=True, check=True).stdout.split()
        assert abs(float(out[1]) - val) < 1e-6


def test_baselines():
    assert abs(B.small_bets_value(1) - 1000) < 1e-9 and abs(B.small_bets_value(2) - 950) < 1e-9
    assert B.no_bonus_value(1) < 1000 and B.no_bonus_value(2) < 1000
