"""第 21 题：信号没有用到未来数据；rank 和 scipy 一致；模拟里放进的机制能被对应的信号找到。"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import extensions as X  # noqa: E402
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


def test_newey_west_and_neutralize():
    rng = np.random.default_rng(4)
    x = rng.normal(0.1, 1, 4000)
    assert abs(X.newey_west_t(x, 0) - x.mean() / x.std(ddof=1) * np.sqrt(len(x))) < 1e-9
    e = rng.normal(size=4004); ma = np.convolve(e, np.ones(5), "valid")[:4000]   # 重叠 5 天之和
    rho = [np.corrcoef(ma[:-j], ma[j:])[0, 1] for j in range(1, 5)]
    assert np.allclose(rho, [0.8, 0.6, 0.4, 0.2], atol=0.05)
    assert abs(X.overlap_inflation(5) - 5.0) < 1e-12
    s = np.array([[1.0, 2.0, 3.0, np.nan]]); z = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(X.neutralize(s, z)[0, :3], 0) and np.isnan(X.neutralize(s, z)[0, 3])
