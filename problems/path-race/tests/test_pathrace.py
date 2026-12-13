import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import pathrace as P  # noqa: E402
import cpprun  # noqa: E402


def test_exact_values():
    me, opp = P.race(10, 6)
    assert abs(me - 233.7667) < 1e-3 and abs(opp - 181.4098) < 1e-3
    assert abs(P.race(6, 10)[0] - 181.0753) < 1e-3
    assert abs(P.race(6, 4)[0] - 285.9772) < 1e-3 and abs(P.race(4, 6)[0] - 284.4259) < 1e-3
    s, f = P.first_order(4, 6)
    assert abs(s - f) < 1e-9 and abs(s - 1000 / 3.5) < 1e-9


def test_cpp_simulation():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "pathrace.cpp"))
    out = subprocess.run([str(exe), "6", "4", "20000"], capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(out[1]) - 285.98) < 0.3 and 9 < float(out[2]) < 11.5
