import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cards as C  # noqa: E402


def test_q1_exact_and_simulation():
    d = C.q1_distribution()
    assert sum(d.values()) == 1 and min(d) == 15 and max(d) == 23
    assert sum(s * p for s, p in d.items()) == Fr(150, 7) == 5 * C.e_max3({1: 3, 2: 3, 3: 3, 4: 3, 5: 3})
    rng = np.random.default_rng(0)                                   # 每局一个随机排列，每 3 张取最大
    deck = np.repeat(np.arange(1, 6), 3)
    x = rng.permuted(np.tile(deck, (100_000, 1)), axis=1).reshape(-1, 5, 3).max(axis=2).sum(axis=1)
    assert abs(x.mean() - 150 / 7) < 0.02 and abs((x == 23).mean() - float(d[23])) < 0.01


def test_cpp_scoring_and_policy_order():
    import cpprun
    exe = cpprun.compile_cpp(HERE.parent / "code" / "cards.cpp")
    out = {m: C.run(exe, m, 150, 9, 16 if m == "roll2" else 24) for m in ("heur", "roll", "roll2", "clair")}
    for m in ("heur", "roll", "roll2"):
        s, masks = out[m]
        assert all(C.score(int(h)) == int(v) for v, h in zip(s, masks))     # C++ 和 Python 计分一致
        assert (C.kept(masks).sum(axis=1) <= 9).all()
    clair = out["clair"][0]
    for m in ("heur", "roll", "roll2"):
        assert (clair >= out[m][0]).all()                                    # 上界：每一局都不低于任何策略
    assert out["heur"][0].mean() < out["roll"][0].mean() < out["roll2"][0].mean() + 1.5


def test_trades_and_pnl():
    d = np.load(HERE.parent / "code" / "sim.npz")
    K = C.kept(d["roll2_m"]); p = K.mean(axis=0)
    side = C.decide(p, margin=0.3); side[[C.UNK_A, C.UNK_B]] = 0
    assert side[C.RED4] == 1 and side[C.BLUE5] == -1 and (side[[5, 6, 10, 11]] == -1).all()
    pnl = C.pnl_samples(K, side, reps=5000)
    assert abs(pnl.mean() - (10 * p[side == 1] - 4).sum() - (3 - 10 * p[side == -1]).sum()) < 1.0
    assert 20 < pnl.mean() < 45 and 4 < pnl.std() < 12


def test_extensions():
    vb, vm, vn = (C.q1_return_variant(k) for k in ("best", "max_mid", "max_min"))
    assert vb == vm and vn < vm < Fr(150, 7)                               # 放回中间那张最优，但比原题低
    d = np.load(HERE.parent / "code" / "sim.npz")
    K = C.kept(d["roll2_m"]).astype(float); p = K.mean(axis=0)
    side = C.decide(p, margin=0.3); side[[C.UNK_A, C.UNK_B]] = 0
    s = side.astype(float)
    full = np.sqrt(10 * (K @ s).var()); diag = np.sqrt(10 * np.sum(s ** 2 * p * (1 - p)))
    assert full > 1.2 * diag                                                # 协方差让风险大约三成
