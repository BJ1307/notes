"""第 21 题：信号没有用到未来数据；rank 和 scipy 一致；C++ 与 Python 逐日一致；模拟里放进的机制能被对应的信号找到。"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import volume_signals as vs  # noqa: E402


def test_rank_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.integers(0, 6, rng.integers(1, 30)).astype(float)
        assert np.allclose(vs.rank(x), rankdata(x) - 1)


def test_rank_ic_matches_spearman():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(5, 80)); f = s * 0.3 + rng.normal(size=(5, 80))
    ics = vs.rank_ic(s, f)
    assert np.allclose(ics, [spearmanr(s[t], f[t])[0] for t in range(5)])


def test_signals_do_not_look_ahead():
    P = vs.simulate_panel(60, 120, seed=2)
    av = vs.abnormal_volume(P["lv"]); t = 70
    lv2 = P["lv"].copy(); lv2[t + 1:] += 100.0                      # 改掉未来的数据
    assert np.allclose(vs.abnormal_volume(lv2)[:t + 1], av[:t + 1], equal_nan=True)
    r2 = P["ret"].copy(); r2[t + 1:] *= -5
    assert np.allclose(vs.amihud(r2, P["dollar_vol"])[:t + 1], vs.amihud(P["ret"], P["dollar_vol"])[:t + 1], equal_nan=True)


def test_forward_return():
    r = np.arange(12.0).reshape(6, 2)
    f = vs.forward_return(r, 2)
    assert np.allclose(f[0], r[1] + r[2]) and np.isnan(f[-2:]).all()


def test_planted_mechanisms_are_found():
    P = vs.simulate_panel(seed=0)
    av = vs.abnormal_volume(P["lv"]); vol = vs.realized_vol(P["ret"])
    f1, f5 = vs.forward_return(P["ret"], 1), vs.forward_return(P["ret"], 5)
    ic = lambda s, f: np.nanmean(vs.rank_ic(s, f))
    assert ic(vs.volume_reversal(av, P["ret"]), f1) > ic(-P["ret"], f1) > 0      # 放量反转比单纯反转强
    assert ic(vs.hvp_signal(av, P["ret"], vol), f5) > 0                          # 放量不动价，之后上涨


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(HERE.parent / "code" / "volume_signals.cpp")
    P = vs.simulate_panel(80, 150, seed=3)
    r, lv = P["ret"], P["lv"]
    inp = f"{r.shape[0]} {r.shape[1]}\n" + "\n".join(" ".join(f"{x:.17g}" for x in row) for row in r) + "\n" + \
          "\n".join(" ".join(f"{x:.17g}" for x in row) for row in lv) + "\n"
    out = np.array([[float(v) for v in line.split()] for line in cpprun.run(exe, inp).splitlines()])
    av = vs.abnormal_volume(lv); vol = vs.realized_vol(r); f1 = vs.forward_return(r, 1)
    want = np.column_stack([vs.rank_ic(av, f1), vs.rank_ic(vs.hvp_signal(av, r, vol), f1), vs.rank_ic(vs.volume_reversal(av, r), f1)])
    assert np.allclose(out, want, equal_nan=True, atol=1e-10)
