import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cards as C  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("exam_card_draft", str(HERE.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_q1_exact_and_simulation():
    d = C.q1_distribution()
    assert sum(d.values()) == 1 and min(d) == 15 and max(d) == 23
    assert sum(s * p for s, p in d.items()) == Fr(150, 7) == 5 * C.e_max3({1: 3, 2: 3, 3: 3, 4: 3, 5: 3})
    assert abs(exam.q1 - 150 / 7) < 1e-12 and abs(exam.q2_base - 7215 / 253) < 1e-12
    x = exam.simulate_q1(100_000)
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
    s2, e2, sd2 = exam.trades(p)
    assert abs(pnl.mean() - (10 * p[side == 1] - 4).sum() - (3 - 10 * p[side == -1]).sum()) < 1.0
    assert 20 < pnl.mean() < 45 and 4 < pnl.std() < 12
