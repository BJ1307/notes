import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import marble as M  # noqa: E402


def test_values_and_closed_forms():
    assert M.solve(99, False)[0] == 25 == M.ev_threshold(50)
    assert M.solve(99, True, "final")[0] == F(83, 2) == M.ev_blue_final()
    assert M.solve(99, True, "now")[0] == F(90584, 2525) == M.ev_blue_now()
    for n in range(1, 15):
        assert M.solve(n, False)[0] == M.ev_threshold(M.stop_threshold(n), n)
        assert M.solve(n, True, "final")[0] == M.ev_blue_final(n)
        assert M.solve(n, True, "now")[0] == M.ev_blue_now(n)
    _, go, _ = M.solve(99, True, "now")
    assert all(go(99 - g, 1, g, 1) for g in range(99))        # 蓝球出现前永远不停


def test_extensions():
    # 拓展 1：r 个红球
    for r in (1, 2, 3, 4, 9):
        v, stop = M.solve_reds(99, r)
        f, g = M.ev_reds_formula(99, r)
        assert v == f and stop == g == -(-99 // (r + 1))
    assert M.ev_reds_formula(99, 2)[0] == 33 * F(68 * 67, 101 * 100)
    # 拓展 2：乘 c 倍
    for c, stop in ((F(1), 50), (F(3, 2), 66), (F(7, 4), 80), (F(2), 99), (F(3), None)):
        assert M.solve_mult(99, c)[1] == stop
    assert M.solve_mult(99, F(1))[0] == 25 and M.solve_mult(99, F(2))[0] == F(90584, 2525)
    # 考官问法：红球倒扣时停在 33，期望 16.83
    assert 33 * F(67, 100) - F(sum(range(33)), 100) == F(1683, 100)
