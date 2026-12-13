import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import highestpay as H  # noqa: E402
import cpprun  # noqa: E402


def test_equilibrium():
    assert abs(H.single(100 / 3) - 50 / 3) < 1e-12
    assert abs(H.A - 11.9382) < 1e-3 and abs(H.B - 28.2114) < 1e-3 and abs(H.G(H.B) - 1) < 1e-9
    for x in (12.5, 18, 24, 28):                       # 区间里无差别
        assert abs(H.payoff_vs_equilibrium(x) - H.A) < 2e-3
    assert H.payoff_vs_equilibrium(40) < H.A and 5 < H.A
    assert abs(H.simulate(20, 200000) - H.A) < 0.15


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "highestpay.cpp"))
    out = subprocess.run([str(exe), "400000"], capture_output=True, text=True, check=True).stdout.split("\n")
    rows = [list(map(float, l.split())) for l in out if l]
    assert all(abs(r[1] - r[2]) < 0.15 for r in rows)
