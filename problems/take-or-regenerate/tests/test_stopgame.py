import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import stopgame as G  # noqa: E402
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("exam_take_or_regenerate", str(HERE.parent / "code" / "exam.py"))
exam = _ilu.module_from_spec(_spec); _spec.loader.exec_module(exam)  # 按路径加载，避免和其他题的 exam.py 同名


def test_closed_forms_match_dp_and_simulation():
    cf = G.closed_forms()
    xs, ps = G.uniform_grid(4000)
    for rule in ("zero", "new", "keep"):
        V, C = G.grid_dp(xs, ps, rule)
        assert abs(G.game_value(xs, ps, V) - cf[rule]["value"]) < 2e-4
    for rule, t in (("zero", G.T_ZERO), ("new", 0.5), ("keep", 2.0)):
        pay, ended, draws = G.simulate(rule, t, n=100_000)
        assert abs(pay.mean() - cf[rule]["value"]) < 0.01 and abs(draws.mean() - cf[rule]["draws"]) < 0.02
    ts = np.linspace(0, 1, 1001)
    assert abs(ts[np.argmax([G.value_threshold_zero(t) for t in ts])] - G.T_ZERO) < 2e-3
    assert abs(ts[np.argmax([G.value_threshold_new(t) for t in ts])] - 0.5) < 2e-3


def test_dice_and_general_distributions():
    xs, ps = G.dice()
    V, _ = G.grid_dp(xs, ps, "zero")
    assert np.allclose(V, [3.5, 3, 3, 4, 5, 6]) and abs(G.game_value(xs, ps, V) - 49 / 12) < 1e-12
    assert abs(G.threshold_zero(stats.norm()) - 0.3722) < 1e-3
    xe, pe = G.dist_grid(stats.expon(), 4000)
    V, C = G.grid_dp(xe, pe, "new")
    assert abs(G.threshold_from(xe, V, C) - 1.0) < 0.01           # 规则 new 的门槛是均值
    xs, ps = G.uniform_grid(4000)
    V, C = G.grid_dp(xs, ps, "zero", cost=0.1)
    assert abs(G.threshold_from(xs, V, C) - G.cost_threshold_uniform(0.1)) < 1e-3


def test_cpp_matches(tmp_path):
    exe = tmp_path / "sg"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE.parent / "code" / "stopgame.cpp"),
                    "-o", str(exe)], check=True)
    out = subprocess.run([str(exe), "sim", "zero", str(G.T_ZERO), "2000000"], capture_output=True, text=True, check=True).stdout.split()
    v = dict(zip(out[0::2], map(float, out[1::2])))
    assert abs(v["mean"] - G.closed_forms()["zero"]["value"]) < 4 * v["se"] + 1e-4
    out = subprocess.run([str(exe), "dice", "new", "6"], capture_output=True, text=True, check=True).stdout.splitlines()
    xs, ps = G.dice(); V, _ = G.grid_dp(xs, ps, "new")
    assert abs(float(out[-1].split()[1]) - G.game_value(xs, ps, V)) < 1e-6


def test_exam_code():
    import random
    sys.path.insert(0, str(HERE.parent / "code"))
    random.seed(1)
    est = sum(exam.play(G.T_ZERO) for _ in range(100_000)) / 100_000
    assert abs(est - G.closed_forms()["zero"]["value"]) < 0.006
    V, g = exam.solve(range(1, 7), [1 / 6] * 6, "zero")
    assert np.allclose(V, [3.5, 3, 3, 4, 5, 6]) and abs(g - 49 / 12) < 1e-12
    _, g2 = exam.solve(range(1, 7), [1 / 6] * 6, "new")
    xs, ps = G.dice(); W, _ = G.grid_dp(xs, ps, "new")
    assert abs(g2 - G.game_value(xs, ps, W)) < 1e-12
