import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_corrtri as T
import cpprun


def test_bounds():
    lo, hi = T.bounds(0.9, 0.9)
    assert abs(lo - 0.62) < 1e-12 and abs(hi - 1) < 1e-12
    for a, b in [(0.3, 0.7), (0.8, -0.2)]:
        lo, hi = T.bounds(a, b)
        assert abs(T.det3(a, b, lo)) < 1e-12 and abs(T.det3(a, b, hi)) < 1e-12
        slo, shi = T.feasible_scan(a, b)
        assert abs(slo - lo) < 3e-3 and abs(shi - hi) < 3e-3


def test_construct_and_slopes():
    x, y, w = T.construct(0.8, 0.6, -1.0)
    assert abs(np.corrcoef(x, w)[0, 1] - 0.0) < 0.01
    a, b, r = T.slopes(x, y)
    assert abs(a * b - r * r) < 1e-12


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "cs_corrtri.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    assert float(out.split("最大差")[1].split("（")[0]) < 1e-4
