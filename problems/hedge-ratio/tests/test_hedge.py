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


def test_extensions():
    naive, leadlag, hy_b, hy_c = H.epps_fix()
    assert naive < 0.05 and abs(leadlag - 0.6) < 0.05 and abs(hy_b - 0.6) < 0.05 and abs(hy_c - 0.6) < 0.05
    res, pop, v2, v1 = H.multi_hedge(n_fit=500, reps=100)
    assert res["B1 和 B2"] < res["只用 B1"] and abs(pop[0] - 0.658) < 1e-3
