import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cs_ambulance as A


def test_formulas():
    pc, w = A.erlang_c(0.5, 1.0, 1)
    assert abs(pc - 0.5) < 1e-12 and abs(w - 1.0) < 1e-12          # M/M/1：要等的概率 = ρ，等待 ρ/(μ − λ)
    assert abs(float(A.move_threshold(3.0)) - 1.125) < 1e-12


def test_city_and_sim():
    Z = A.city(); home = A.base_fleet(Z)
    assert len(Z) == 25 and len(home) == 55
    C = A.calls(Z, seed=1)
    S, B = A.simulate(Z, C, home, seed=2)
    m = A.metrics(S)
    assert 0.5 < m["危急8分钟内"] < 0.85 and (S.resp >= S.travel - 1e-9).all()
    cover = A.coverage_matrix(Z, hour=18, target=10)
    picks = A.greedy_add(Z, home, 3, 0.7, cover, A.zone_weight(Z, range(17, 23)))
    assert all(Z.borough[j] == "Bronx" for j, _ in picks)
    S2, _ = A.simulate(Z, C, home + [j for j, _ in picks], seed=2)
    assert A.metrics(S2)["危急8分钟内"] > m["危急8分钟内"] + 0.03


def test_exam_code_and_milp():
    import ambulance_exam as E
    for a in (20, 45, 52):
        assert abs(E.erlang_c(a, 55) - A.erlang_c(a / 60, 1 / 60, 55)[0]) < 1e-12
    Z = A.city(); home = A.base_fleet(Z)
    cover = A.coverage_matrix(Z, hour=18, target=10); w = A.zone_weight(Z, range(17, 23))
    picks, val = A.milp_add(Z, home, 3, 0.7, cover, w)
    g = [j for j, _ in A.greedy_add(Z, home, 3, 0.7, cover, w)]
    assert sorted(picks) == sorted(g)
    p, mw = A.mgn_sim(45, customers=40_000)
    assert abs(p - A.erlang_c(45 / 60, 1 / 60, 55)[0]) < 0.03
