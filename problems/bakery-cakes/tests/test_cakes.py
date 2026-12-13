import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cakes as C  # noqa: E402
import cpprun  # noqa: E402


def test_small_orders():
    V, best = C.solve(3)
    assert V[1] == 20 and best[1] == 1
    assert V[2] == F(170, 7) and best[2] == 3
    assert C.x1_bake_two() == F(70, 3)
    cmp = C.x2_compare()
    assert cmp[2] == F(80, 3) and cmp[3] == F(170, 7) and min(cmp, key=cmp.get) == 3


def test_cpp_matches_python():
    Vf, bf = C.solve(100, exact=False)
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cakes.cpp"))
    out = subprocess.run([str(exe), "12000", "1000000"], capture_output=True, text=True, check=True).stdout.split()
    assert abs(float(out[2]) - Vf[100]) < 1e-6 and int(out[3]) == bf[100] == 174
    n1, short = int(out[4]), int(out[5])
    assert abs(short - 5655) <= 5                                   # 第一批约少烤 5655 个
    z, sigma, approx = C.first_batch_paper(10**6, 9e-4)
    assert abs(approx - n1) < 200                                   # 纸笔近似和动态规划只差一百多个
