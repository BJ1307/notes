import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cpprun  # noqa: E402
import tradesys as T  # noqa: E402


def test_controls_fire():
    s = T.run(2000, 1, False)
    assert s.gap_seq == 400 and s.recovered_at == 408 and s.killed_at == -1
    assert s.rejects["qty"] == 1 and s.rejects["position"] == 1 and s.rejects["band"] == 1
    assert s.counts["sent"] == s.counts["filled"] + s.counts["canceled"] + len(s.open_orders)
    for t, mid, pos, pnl, stale, killed in s.history:
        assert abs(pos) <= s.limits.max_pos
    tr = T.run(2000, 1, True)
    assert tr.killed_at > 0 and tr.pos == 0 and tr.pnl() > 2 * tr.limits.max_loss


def test_normal_day_profitable_across_seeds():
    for seed in range(1, 6):
        s = T.run(2000, seed, False)
        assert s.killed_at == -1 and s.pnl() > 0


def test_risk_exam_cpp_matches_python():
    """C++ 的风控函数和 Python 骨架里的 risk_check 在同样的状态下给出同样的结论。"""
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "risk_exam.cpp"))
    cases = [(0, 0, 4, 3, 0, 0, 1, 3, 100, 100), (0, 0, 4, 0, 0, 0, 1, 3, 100, 100), (0, 0, 0, 7, 7, 0, 1, 3, 100, 100),
             (0, 0, 0, 0, 0, 0, 1, 500, 100, 100), (0, 0, 0, 0, 0, 0, 1, 1, 200, 100), (0, 0, 0, 0, 0, 3, 1, 1, 100, 100),
             (0, 1, 0, 0, 0, 0, 1, 1, 100, 100), (1, 0, 0, 0, 0, 0, -1, 1, 100, 100), (0, 0, -6, 0, 1, 0, -1, 2, 100, 100)]
    out = cpprun.run(exe, "\n".join(" ".join(map(str, c)) for c in cases) + "\n").split()
    assert out == ["position", "pass", "position", "qty", "band", "rate", "stale", "killed", "position"]
    for c, o in zip(cases, out):
        killed, stale, pos, pb, ps, win, side, qty, price, ref = c
        s = T.System()
        s.killed_at = 1 if killed else -1
        s.stale = bool(stale)
        s.pos, s.mid = pos, ref
        s.open_orders = ([T.Order(1, 1, pb, ref, 0)] if pb else []) + ([T.Order(2, -1, ps, ref, 0)] if ps else [])
        s.sent_times = [100] * win
        r = s.risk_check(100, side, qty, price)
        assert (r or "pass") == o, (c, r, o)


def test_no_kill_switch_loses_much_more():
    s = T.run(2000, 1, True, T.Limits(max_loss=-10 ** 9))
    assert s.pnl() < -1800
