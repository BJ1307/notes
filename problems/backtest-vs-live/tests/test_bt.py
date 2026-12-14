"""第 43 题：玩具回测引擎的每一步都和设计一致。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import bt  # noqa: E402


def test_rng_is_standard_normal():
    z = bt.normals(123, 200000)
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
    assert int(bt.splitmix64(0, 1)[0]) == 0xE220A8397B1DCDAF        # splitmix64(0) 的第一个输出（公认的参考值）


def test_waterfall_each_issue_hurts():
    rows = bt.waterfall()
    s = [r[3] for r in rows]
    assert s[0] > s[1] > s[2] > s[3] > 0 > s[4]
    assert abs(s[2] / s[1] - bt.Params().rho) < 0.05                  # 延迟 1 天，夏普约乘以 ρ


def test_capacity_and_evidence():
    cap = bt.capacity_curve()
    rets = [r[1] for r in cap]
    assert rets == sorted(rets, reverse=True)                          # 规模越大，收益率越低
    dollars = [r[1] * r[0] for r in cap]
    assert 0.002 < cap[max(range(len(cap)), key=lambda i: dollars[i])][0] < 0.01
    ev = bt.evidence()
    assert ev["diff_corr_next"] > 0.99 and ev["diff_max"] < 0.05       # 差异很小，但和未来高度相关
    ic = ev["ic_by_lag"]
    assert ic[0] > ic[1] > ic[2] > ic[3] > 0
    assert abs(ev["impact_slope"] - ev["impact_true"]) < 2e-4


def test_overfit_and_noise():
    top, after = bt.best_of_many(100, trials=100)
    assert top > 0.9 and abs(after) < 0.2
    assert abs(bt.prob_losing(1.0, 1.0) - 0.1587) < 1e-3
