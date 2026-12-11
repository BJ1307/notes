import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import multifreq as M  # noqa: E402


def test_ic_term_structure_matches_theory():
    big = M.simulate(seed=3, days=1000)
    for h, icf, ics in M.ic_curve(big, [1, 10, 60, 300]):
        tf, ts = M.theory_ic(h)
        assert abs(icf - tf) < 0.012 and abs(ics - ts) < 0.012
    # 快特征在短周期占优、慢特征在长周期占优
    (h1, f1, s1), (h2, f2, s2) = M.ic_curve(big, [10, 1000])
    assert f1 > s1 and s2 > f2


def test_components_and_combination():
    sim = M.simulate()
    p = M.fit_components(sim, 200)
    assert abs(p["beta_f"] - M.BETA_F) < 0.005 and abs(p["phi"] - M.PHI) < 0.005
    res, _ = M.compare_at_horizon(sim, 60)
    assert res["两个一起做 OLS"] > max(res["只用快特征"], res["只用慢特征"])
    assert abs(res["各自估计、按周期叠加"] - res["两个一起做 OLS"]) < 0.003
    prec = M.slow_coef_precision(sim)
    b1, se1 = prec["逐秒回归（按天聚类）"]
    b2, se2 = prec["日数据回归"]
    assert abs(b1 - b2) < 1e-6 and abs(se1 / se2 - 1) < 0.15     # 同样的信息量
    m = M.timing_markout(sim)
    assert m["按快信号挑时刻"] > m["均匀买"]


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "multifreq.cpp"))
    out = cpprun.run(exe, "1 250 1 10 60\n").strip().split("\n")
    sim = M.simulate()
    for line, (h, icf, ics) in zip(out[:3], M.ic_curve(sim, [1, 10, 60])):
        parts = line.split()
        assert int(parts[1]) == h and abs(float(parts[3]) - icf) < 1e-9 and abs(float(parts[5]) - ics) < 1e-9
    p = M.fit_components(sim, 200)
    parts = out[3].split()
    assert abs(float(parts[1]) - p["beta_f"]) < 1e-9 and abs(float(parts[5]) - p["kappa_s"]) < 1e-7
    pred = M.term_structure(sim["F"][:5], sim["S"][0], 60, p)
    assert np.allclose([float(l.split()[3]) for l in out[4:9]], pred, atol=1e-8)
