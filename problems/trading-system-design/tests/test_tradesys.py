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


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "tradesys.cpp"))
    for seed in (1, 2, 3):
        for trend in (0, 1):
            out = cpprun.run(exe, f"2000 {seed} {trend}\n").strip()
            assert out == T.summary(T.run(2000, seed, bool(trend)))
