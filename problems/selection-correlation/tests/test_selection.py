import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import selection as S  # noqa: E402


def test_rules_and_theory():
    iq, eq = S.population(200_000, 3)
    res = {r: c for r, _, c in S.table(iq, eq, 0.3)}
    assert abs(res["none"]) < 0.01 and abs(res["iq"]) < 0.015 and abs(res["and"]) < 0.015
    assert res["sum"] < -0.5 and res["or"] < -0.5 and res["soft"] < -0.3
    for q in (0.1, 0.3, 0.6):
        m = S.select(iq, eq, "sum", q)
        assert abs(S.corr(iq[m], eq[m]) - S.theory_sum(q)) < 0.02
    assert S.theory_sum(0.99) > S.theory_sum(0.5) > S.theory_sum(0.05)   # 越挑剔越负


def test_conditional_corr():
    for rho, a in [(0.3, 1.5), (0.5, 1.0), (0.5, 0.0)]:
        assert abs(S.conditional_corr(rho, a) - S.conditional_corr_sim(rho, a)) < 0.01
    assert S.conditional_corr(0.3, 2.0) > 0.3


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "selection.cpp"))
    out = cpprun.run(exe, "50000 4 0.2\n").split()
    iq, eq = S.population(50_000, 4)
    for i, rule in enumerate(["none", "iq", "and", "sum", "or"]):
        m = S.select(iq, eq, rule, 0.2)
        assert out[3 * i] == rule and int(out[3 * i + 1]) == int(m.sum())
        assert abs(float(out[3 * i + 2]) - S.corr(iq[m], eq[m])) < 1e-9
