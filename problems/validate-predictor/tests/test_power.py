"""第 25 题：IC 的计算、sd(IC) ≈ 1/√N、中性化、需要天数的公式和蒙特卡罗一致、Newey-West、C++ 与 Python 一致。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import power as P  # noqa: E402


def test_daily_ic_matches_numpy():
    D = P.simulate_panel(N=50, T=20, seed=2)
    ic = P.daily_ic(D["signal"], D["ret"])
    assert np.allclose(ic, [np.corrcoef(D["signal"][t], D["ret"][t])[0, 1] for t in range(20)])


def test_clean_signal_ic_noise_is_one_over_root_n():
    D = P.simulate_panel(T=2000, seed=3)
    ic = P.daily_ic(D["signal"], D["ret"])
    assert abs(ic.std(ddof=1) * np.sqrt(500) - 1) < 0.1


def test_tilts_inflate_noise_and_neutralizing_fixes_it():
    D = P.simulate_panel(T=2000, seed=4, ind_tilt=0.4, beta_tilt=0.4)
    raw = P.daily_ic(D["signal"], D["ret"])
    neu = P.daily_ic(P.neutralize_beta(P.neutralize(D["signal"], D["ind"]), D["beta"]), D["ret"])
    assert raw.std() > 1.6 * neu.std()
    assert abs(neu.std() * np.sqrt(500) - 1) < 0.1
    assert neu.mean() > raw.mean()


def test_required_days_gives_requested_power():
    rng = np.random.default_rng(5)
    ic, sd = 0.02, 0.08
    T = int(round(P.required_days(ic, sd, 1.96, 0.8)))
    hits = [P.t_stat(rng.normal(ic, sd, T)) > 1.96 for _ in range(4000)]
    assert abs(np.mean(hits) - 0.8) < 0.03
    assert abs(P.power_curve(ic, sd, T) - 0.8) < 0.01


def test_newey_west_fixes_overlap_false_positives():
    naive = nw = 0
    for s in range(120):
        D = P.simulate_panel(N=150, T=250, ic=0.0, persist=0.9, seed=100 + s)
        r5 = np.array([D["ret"][t:t + 5].sum(0) for t in range(246)])
        x = P.daily_ic(D["signal"][:246], r5)
        naive += abs(P.t_stat(x)) > 1.96
        nw += abs(P.newey_west_t(x, 4)) > 1.96
    assert naive > 2.5 * nw and naive / 120 > 0.2


def test_min_track_record():
    sr = 0.1
    assert np.isclose(P.min_track_record(sr), 1 + (1 + sr ** 2 / 2) * (1.6448536269514722 / sr) ** 2)
    assert P.min_track_record(sr, skew=-1, kurt=6) > P.min_track_record(sr)
    assert np.isclose(P.years_for_sharpe(1.0), 1.96 ** 2)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "power.cpp")
    D = P.simulate_panel(N=40, T=60, seed=7, persist=0.5)
    s, r = D["signal"], D["ret"]
    fmt = lambda M: "\n".join(" ".join(f"{v:.17g}" for v in row) for row in M)
    out = list(map(float, cpprun.run(exe, f"60 40 3\n{fmt(s)}\n{fmt(r)}\n").split()))
    ic = P.daily_ic(s, r)
    want = [ic.mean(), ic.std(ddof=1), P.t_stat(ic), P.newey_west_t(ic, 3), P.required_days(ic.mean(), ic.std(ddof=1)),
            P.required_days(ic.mean(), ic.std(ddof=1), 1.96, 0.8), P.required_days(ic.mean(), ic.std(ddof=1), 3.0, 0.8)]
    assert np.allclose(out, want, rtol=1e-8)
