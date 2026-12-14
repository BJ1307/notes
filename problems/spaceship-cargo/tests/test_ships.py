import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE.parents[2] / "shared"))
import ships as S  # noqa: E402


@pytest.fixture(scope="module")
def csv():
    return S.survivors_csv(S.SEED_CSV)


def test_csv_matches_the_notes(csv):
    s, full = csv
    assert len(full) == 1000 and len(s) == 212 and (s.asteroids == 0).all()
    pd.testing.assert_frame_equal(s, pd.read_csv(CODE / "data" / "survivors.csv"), check_dtype=False)


def test_junk_truncation_and_pirate_residuals(csv):
    s, _ = csv
    t = S.junk_per_hit(s)["mean"]
    assert abs(t[1] - 34) < 1.5 and t[3] < t[1] - 3                     # 3 次碎片被截断
    r = S.pirate_residual(s, t[1])["mean"]
    assert 57 < r[0] < 63 and 35 < r[1] < 45 and 18 < r[2] < 28         # 约 60、40、20 多


def test_pirate_rate_correction(csv):
    s, _ = csv
    q = S.q_survive_given_k(S.TRUE)
    assert abs(q[1] - 0.455) < 0.01
    b, naive = S.fit_pirate_rate(s, q)
    assert naive < 0.006 and 0.008 < b < 0.015


def test_trials_recover_parameters():
    import make_grids as M
    obs, est = M.run_experiments()
    assert len(obs["E1"]) > 9900 and est["pirates_empty"] == 0
    assert abs(est["lam_a"] - 0.85) < 0.03 and abs(est["lam_j"] - 1.5) < 0.04 and abs(est["mu_j"] - 34) < 0.5
    assert est["b2_naive"] < 0.0085 and abs(est["b"] - 0.01) < 0.0008
    assert abs(est["cannon_factor_4"] - 0.9 ** 4) < 0.02 and est["kept_values"] == [0.3, 0.7]


def test_cached_grids():
    g = {n: pd.read_csv(CODE / "data" / f"grid_{n}.csv") for n in ("true", "final", "base100")}
    best = g["true"].iloc[0]
    assert (int(best.ast), int(best.cannons), int(best.hp), int(best.cargo), bool(best.junk_shield)) == (2, 3, 145, 100, False)
    for n in ("final", "base100"):
        r = g[n].iloc[0]
        assert (r.ast, r.cannons, r.hp, r.cargo) == (best.ast, best.cannons, best.hp, best.cargo)
    e, _ = S.expected_delivery(100, 145, 3, False, 2)                    # 缓存和现场模拟一致
    assert abs(e - best.delivered) < 1e-6


def test_simple_variant():
    b = S.simple_best().iloc[0]
    assert (b.hp, b.cargo, b.thrusters, b.cannons, b.forcefield) == (33, 267, 0, 0, 0)
    assert abs(b.survive - 0.97 * 0.98) < 1e-12


@pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
def test_cpp_grid_agrees(tmp_path):
    exe = tmp_path / "g"
    subprocess.run(["g++", "-O2", "-std=c++17", str(CODE.parent / "cpp" / "ships_grid.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe), "0.85", "1.5", "34", "8", "0.01", "20", "100", "4000"], capture_output=True, text=True).stdout
    from io import StringIO
    top = pd.read_csv(StringIO(out))
    assert (top.forcefield == 0).all() and (top.ast == 2).all()
    assert abs(top.delivered.iloc[0] - 51.4) < 1.5


def test_exam_script_calibrates_and_picks_flat_optimum():
    out = subprocess.run([sys.executable, "ships2_exam.py"], cwd=CODE, capture_output=True, text=True, check=True).stdout
    assert "海盗 0" in out and "E5 生还 0.698（预测 0.721）" in out
    assert "校准后海盗频率 0.0100；最终配置：2 个推进器、3 门炮、HP 135、货 110" in out


def test_variants_are_detectable():
    from ships import VARIANTS, fit_trial_lambda, q_given_k
    A, B, C, _ = (VARIANTS[k][0] for k in "ABCD")
    e1A = S.observe(dict(cargo=0, hp=200, ast_shields=5), A, seed=1)
    assert e1A.pirates.mean() > 0.5                                           # A：空船也有海盗
    e2B = S.observe(dict(cargo=100, hp=200), B, seed=2)
    assert len(e2B) / 10000 > np.exp(-0.85) + 0.2                             # B：生还率超过躲过小行星的概率
    clean = e2B[(e2B.pirates == 0) & (e2B.junk == 0)].hp
    assert set(clean.unique()) <= {200.0, 160.0, 120.0, 80.0, 40.0}
    dmg = dict(lam_j=1.5, mu_j=34, sd_j=8, p_lo=20, p_hi=100)
    assert abs(fit_trial_lambda(e1A.pirates, q_given_k(200, dmg, kmax=8)) - 1.0) < 0.05
    v = pd.read_csv(CODE / "data" / "variants.csv").set_index("variant")
    assert (v.loc["C", "cannons"], v.loc["B", "ast"]) == (0, 1) and (v.best >= v.default).all()


def test_simple_version_breakevens():
    import ships as S2
    lo, hi = S2.wilson(3, 100)
    assert 0.0102 < lo < 0.0103 and 0.084 < hi < 0.085
    r = dict(S2.simple_sensitivity("asteroid", [0.07, 0.08]))
    assert r[0.07]["thrusters"] == 0 and r[0.08]["thrusters"] == 1      # 打平在 20/267 ≈ 7.5%
    r = dict(S2.simple_sensitivity("junk", [0.05, 0.06]))
    assert r[0.05]["hp"] == 21 and r[0.06]["hp"] == 33                  # 打平在 12/225.6 ≈ 5.3%
    assert S2.SIMPLE["asteroid"][1] == 0.03 and S2.SIMPLE["junk"][1] == 0.1   # 改完要恢复


def test_part1_exam_python_and_cpp_agree():
    import cpprun
    py = subprocess.run([sys.executable, "ships1_exam.py"], cwd=CODE, capture_output=True, text=True, check=True).stdout
    exe = cpprun.compile_cpp(CODE / "ships1_exam.cpp")
    cpp = subprocess.run([str(exe), "data/survivors.csv"], cwd=CODE, capture_output=True, text=True, check=True).stdout
    for v in ("34.5", "34.2", "29.2", "60.7", "38.8", "22.5", "0.320", "0.132"):
        assert v in py and v in cpp


def test_extensions():
    import numpy as np
    s, full = S.survivors_csv(S.SEED_CSV)
    mu1 = float(s[(s.pirates == 0) & (s.junk == 1)].eval("100 - hp").mean())
    bhat, _ = S.fit_pirate_rate(s, S.q_survive_given_k(S.TRUE))
    lam, L, ll = S.fit_junk_rate(s.junk, S.q_survive_given_m(dict(S.TRUE, mu_j=mu1, sd_j=7.2, b=bhat)))
    ci = L[ll > ll.max() - 1.92]
    assert ci.min() < 1.5 < ci.max() and lam > s.junk.mean() + 0.3
    sim = np.random.default_rng(7).uniform(20, 100, (20000, 21))
    mn, mx = sim.min(1), sim.max(1)
    assert abs((mn - (mx - mn) / 20).mean() - 20) < 0.2 and abs((mx + (mx - mn) / 20).mean() - 100) < 0.2
