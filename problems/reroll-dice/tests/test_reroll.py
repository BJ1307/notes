import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import reroll as R  # noqa: E402


def test_die():
    assert R.ev(4) == F(17, 4)                                   # 1 到 3 重掷：期望 4.25
    assert R.outcome(4, 5) == (F(29, 72), F(7, 36)) and R.score(4, 5) == F(1, 2)
    assert R.symmetric_equilibria() == [4, 5]
    assert R.value_keep(4, 4) == R.value_reroll(4) == F(3, 8)     # 手里是 4 时留不留一样


def test_continuous():
    assert abs(R.best_threshold_cont(R.GOLDEN) - R.GOLDEN) < 1e-12
    assert R.win_cont(R.GOLDEN, 0.5) > 0.5 and abs(R.win_cont(0.3, 0.3) - 0.5) < 1e-12
    assert [round((k - 1) / 100, 2) for k in R.symmetric_equilibria(100)] == [0.62]


def test_extensions():
    # 拓展 1：重掷两次，连续版本 (0.7428, 0.6572)，和 400 面骰的不动点一致
    a, b = R.two_reroll_eq()
    assert abs(a - 0.742807) < 1e-5 and abs(b - 0.657174) < 1e-5
    assert max(abs(x) for x in R.two_reroll_conditions(a, b)) < 1e-12
    n, k1, k2 = 400, 298, 264
    assert R.best_response2(R.final_dist2(k1, k2, n), n) == (k1, k2)
    assert abs((k1 - 1) / n - a) < 0.005 and abs((k2 - 1) / n - b) < 0.005
    # 拓展 2：平局算输，最优反应互相追；混合 2/5、3/5 时阈值 4 和 5 一样好且最好
    assert R.best_responses_win_only(4)[0] == [5] and R.best_responses_win_only(5)[0] == [4]
    q = F(2, 5)
    d4, d5 = R.final_dist(4), R.final_dist(5)
    mix = {v: q * d4[v] + (1 - q) * d5[v] for v in range(1, 7)}
    vals = {k: sum(R.final_dist(k)[x] * mix[y] for x in range(1, 7) for y in range(1, 7) if x > y) for k in range(1, 8)}
    assert vals[4] == vals[5] == F(2, 5) and max(vals.values()) == F(2, 5)
