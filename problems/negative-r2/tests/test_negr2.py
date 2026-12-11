import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import negr2 as N  # noqa: E402


def test_ols_with_intercept_never_negative_without_can_be():
    assert N.random_ols_min_r2(3000) >= -1e-12
    x, y = N.make_offset_data()
    assert N.r2(y, N.ols_fit(x, y, False)[1]) < -20
    assert 0 < N.r2(y, N.ols_fit(x, y)[1]) < 0.1


def test_ridge_unpenalized_intercept_in_zero_to_ols():
    x, y = N.make_offset_data()
    r_ols = N.r2(y, N.ols_fit(x, y)[1])
    rows = N.ridge_path(x, y, np.logspace(-2, 5, 30))
    vals = [r["r2_c"] for r in rows]
    assert all(r["ok"] for r in rows)
    assert all(0 <= v <= r_ols + 1e-12 for v in vals) and all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))
    assert rows[-1]["r2_all"] < -20


def test_cpp_matches(tmp_path):
    exe = tmp_path / "negr2"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE.parent / "code" / "negr2.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], input="40 1 5.0 0.3 0 1 10 100 1000\n", capture_output=True, text=True, check=True).stdout.splitlines()
    x, y = N.make_offset_data()
    assert abs(float(out[0].split()[3]) - N.r2(y, N.ols_fit(x, y, False)[1])) < 1e-8
    for line, r in zip(out[1:], N.ridge_path(x, y, [0, 1, 10, 100, 1000])):
        p = line.split()
        assert abs(float(p[3]) - r["r2_c"]) < 1e-8 and abs(float(p[5]) - r["r2_all"]) < 1e-8
