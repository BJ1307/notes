import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import shepp as S  # noqa: E402
import cpprun  # noqa: E402


def test_small_and_26():
    assert S.value(3, 2) == F(3, 2) and S.value(2, 2) == F(2, 3)
    assert S.value(1, 1) == F(1, 2) and S.value(2, 1) == F(4, 3) and S.value(1, 2) == 0
    assert abs(float(S.value(26, 26)) - 2.624475548993925) < 1e-12
    assert all(g <= b for g, b in S.stop_set(26, 26))          # 好球多于坏球时从不停


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "shepp.cpp"))
    out = subprocess.run([str(exe), "26", "26"], capture_output=True, text=True, check=True).stdout.split("\n")
    assert abs(float(out[0].split()[1]) - 2.624475548993925) < 1e-9
