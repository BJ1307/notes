import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import tower as T  # noqa: E402
import cpprun  # noqa: E402


def test_main_and_followups():
    assert T.outcome(5, 4) == ("Villain", "超时默认", 100)          # 原题：和棋，期限判 Villain
    assert T.outcome(4, 4)[0] == "Villain" and T.outcome(3, 4) == ("Hero", "强制获胜", 5)
    assert T.outcome(5, 4, first="V") == ("Villain", "强制获胜", 7)
    assert T.outcome(5, 4, default="H")[0] == "Hero"
    assert T.outcome(5, 4, dl=1) == ("Villain", "强制获胜", 8)
    assert not T.can_beat_fixed(T.villain_strategy, "V", 5, 4)      # Villain 的连续威胁策略打不破
    assert not T.can_beat_fixed(T.hero_strategy_default_h, "H", 5, 4)
    assert T.solve(5, 4, hero_can_build=False)["V"][T.start()] == 8  # 只防守：Villain 招满 4 个工人直接赢


def test_general_rule():
    for a in range(1, 7):
        for b in range(1, 13):
            assert (T.outcome(a, b, T=10 ** 6)[0] == "Hero") == (b >= max(a, 2 * a - 3))


def test_cpp_matches_python():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "tower.cpp"))
    for a, b, first, dl in ((5, 4, "H", -1), (3, 4, "H", -1), (5, 4, "V", -1), (5, 4, "H", 1), (6, 9, "H", -1)):
        out = subprocess.run([str(exe), str(a), str(b), first, str(dl)], capture_output=True, text=True, check=True).stdout.split()
        d = T.solve(a, b, None if dl < 0 else dl)
        s = T.start(first)
        exp = [d["H"][s], d["V"][s]]
        assert [int(out[1]), int(out[3])] == [x if x < T.INF else -1 for x in exp]
