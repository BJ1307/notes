import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import backtest as B  # noqa: E402


def test_overfit_and_cv_leak():
    d, tr, te = B.poly_curve(reps=40)
    assert tr[-1] < tr[3] and te[-1] > 10 * te[3]          # 训练误差一直降，测试误差先降后升
    X, y = B.leaky_data()
    cv = B.cv_scores(X, y)
    assert cv["随机打乱的 K 折"] > 0.3 and cv["走步验证（只用过去，隔开 h）"] < 0


def test_selection_and_lookahead():
    rows = B.selection_bias(Ns=(1, 100), reps=60)
    assert rows[1][1] > 1.4 and abs(rows[1][3]) < 0.4
    assert abs(B.expected_max_normal(1000) - 3.25) < 0.05
    sr0, p = B.deflated_sharpe(2.5, 504, 1000)
    assert 2.0 < sr0 < 2.6 and p < 0.95
    la = B.lookahead_demos()
    assert la["信号错位一期（用当天收益交易当天）"] > 10 and la["IC_bug"] > la["IC_ok"] + 0.05


def test_cpp_matches(tmp_path):
    exe = tmp_path / "bt"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "backtest.cpp"),
                    "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    pos = np.sign(rng.standard_normal(3000)); ret = 0.01 * rng.standard_normal(3000)
    inp = "3000 0.001 252\n" + " ".join(f"{v:.17g}" for v in pos) + "\n" + " ".join(f"{v:.17g}" for v in ret)
    out = subprocess.run([str(exe)], input=inp, capture_output=True, text=True, check=True).stdout.split()
    v = dict(zip(out[0::2], map(float, out[1::2])))
    b = B.backtest(pos, ret, 0.001, 252)
    for k in ("sharpe", "turnover", "maxdd", "hit"):
        assert abs(v[k] - b[k]) < 1e-5
