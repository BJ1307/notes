import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT.parents[1] / "shared"))
import product as PR  # noqa: E402
import cpprun  # noqa: E402


def test_fair_values():
    assert abs(PR.V[0] - 8.888571753548693) < 1e-9
    over = ((91 / 6) ** 2 - 12.25) / 24.5
    assert abs(PR.V[0] - (100 + over) / 12.25) < 1e-3              # 更新过程的近似几乎准确
    assert abs(PR.visit_probs().sum() - PR.V[0]) < 1e-9             # 停留概率之和 = 期望回合数
    for x in (0, 50, 90):
        assert abs(np.mean([PR.cond_value(x, a) for a in range(1, 7)]) - PR.V[x]) < 1e-9


def test_market_rules():
    assert abs(PR.expected_units(20) - 10 * (1 - 0.9 ** 20)) < 1e-12
    c, S, e = PR.best_market(0, 1, smax=20)
    assert S == 20 and e > 7                                         # 2 wide 盖住全部 6 种结果：数量越大越好
    c, S, e = PR.best_market(0, 6, smax=20)
    assert S < 20                                                    # 盖不住时要控制数量
    assert PR.per_game_ev(PR.policy_cond) > PR.per_game_ev(PR.policy_naive)


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(ROOT / "cpp" / "product.cpp")
    out = subprocess.run([str(exe), "20"], capture_output=True, text=True, check=True).stdout.split("\n")
    for line in out[::37]:
        p = line.split()
        if len(p) == 5:
            x, a, e = int(p[0]), int(p[1]), float(p[4])
            assert abs(PR.best_market(x, a, smax=20)[2] - e) < 1e-6


def test_simulation_matches_expectation():
    pnl, trades = PR.simulate(PR.policy_cond, games=3000, seed=3)
    assert abs(pnl.mean() - PR.per_game_ev(PR.policy_cond)) < 2.0
