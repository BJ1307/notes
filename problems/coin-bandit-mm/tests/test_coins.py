import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import coins as C  # noqa: E402


def test_extensions():
    assert abs(C.blom_max(9) - 1.494) < 1e-3
    a = C.alpha_for_sigma(0.15)
    for h, t in ((2, 1), (28, 12), (0, 0)):
        sd = C.post_sd(a, h, t)
        exact = -C.market_ev(a, h, t, 0.06, informed=True, can_decline=True)[1]
        assert abs(C.adverse_normal(sd, 0.06) - exact) < 0.003           # 正态近似和 Beta 后验的精确值差不到 0.3 个点


def test_values_and_simulation():
    v = [C.game_value(s) for s in (0.05, 0.1, 0.15, 0.2)]
    assert all(x < y for x, y in zip(v, v[1:])) and 50 < v[0] < 53       # 越分散越值钱；σ → 0 时接近 50
    a = C.alpha_for_sigma(0.15)
    heads, tried = C.simulate(a, 0.15, games=3000, seed=5)
    assert abs(heads.mean() - v[2]) < 1.0                                 # Beta 近似下的价值和截断正态的模拟接近
    assert C.explore_commit(5, 0.15, games=20000) < v[2] - 4              # 先各试 5 次再定，差很多


def test_small_questions():
    a = C.alpha_for_sigma(0.15)
    assert abs(C.post_mean(a, 3, 1) - 0.5709) < 1e-3
    val, first, vA, vB = C.two_arm(a + 3, a + 1, a + 30, a + 10, 20)
    assert first == "B"                                                   # 30/40 比 3/4 好，剩很多次也一样
    c, half = C.market_ev(a, 28, 12, 0.03, informed=False)
    assert half == 0.03 and abs(c - 0.66) < 0.005
    assert C.market_ev(a, 0, 0, 0.06, informed=True, can_decline=True)[1] < 0
    W, pol = C.solve(C.alpha_for_sigma(0.2887), keep_policy=True)
    th = dict((m, pm) for m, h, pm in C.thresholds(1.0, pol, 8, 90))
    assert 0.65 < th[10] < 0.8                                            # 先验很分散、早期：低于七成左右就换
