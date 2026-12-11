import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import hedge as H  # noqa: E402


def test_product_and_symmetry():
    a, b = H.factor_pair()
    r = H.ratios(a, b)
    assert abs(r["_product"] - r["_rho"] ** 2) < 1e-12
    for name, ab, ba, prod in H.swap_check(a, b):
        if name == "OLS(A|B)":
            assert abs(prod - r["_rho"] ** 2) < 1e-12
        else:
            assert abs(prod - 1) < 1e-12
    vs = {k: H.hedged_var(a, b, r[k]) for k in ("OLS(A|B)", "1/OLS(B|A)", "RMA（几何平均）", "TLS（垂直距离）")}
    assert min(vs, key=vs.get) == "OLS(A|B)"
    assert r["OLS(A|B)"] < r["RMA（几何平均）"] < r["1/OLS(B|A)"]


def test_pitfalls():
    rows = H.attenuation()
    assert all(abs(h - th) < 0.03 for _, h, th, _, _ in rows)
    e = H.epps()
    assert e[0][1] < 0.1 and e[-1][1] > 0.5
    s = H.spurious(400)
    assert s["levels"][0] > 0.7 and s["returns"][0] < 0.08
    roll = H.rolling()
    assert roll["真实 β"] < min(v for k, v in roll.items() if isinstance(k, int))
    assert roll[120] < roll[20] and roll[120] < roll[1000]


def test_cpp_matches(tmp_path):
    exe = tmp_path / "hedge"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE.parent / "code" / "hedge.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], input="ratios 500 1\nrolling 3000 11 3 20 120 1000\n",
                         capture_output=True, text=True, check=True).stdout.splitlines()
    a, b = H.factor_pair()
    r = H.ratios(a, b)
    p = out[0].split()
    assert abs(float(p[1]) - r["OLS(A|B)"]) < 1e-9 and abs(float(p[7]) - r["TLS（垂直距离）"]) < 1e-9
    roll = H.rolling(windows=(20, 120, 1000))
    for line, W in zip(out[1:], (20, 120, 1000)):
        assert abs(float(line.split()[3]) - roll[W]) < 1e-9
