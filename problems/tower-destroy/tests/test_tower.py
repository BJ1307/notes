import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import tower as T  # noqa: E402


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


def test_extensions():
    # 拓展 1：三分类（先手 f、后手 s）
    for a in range(1, 8):
        for b in range(1, 15):
            d = T.solve(a, b)
            for first in "HV":
                s0 = T.start(first)
                h, v = d["H"][s0] < T.INF, d["V"][s0] < T.INF
                f, sec = (a, b) if first == "H" else (b, a)
                fw, sw = (h, v) if first == "H" else (v, h)
                assert fw == (sec >= max(f, 2 * f - 3)) and sw == (f >= max(sec + 1, 2 * sec - 1))
    # 拓展 2：每人最多摧毁 k 次，Villain 第 6 + 2k 步赢
    for k in range(0, 5):
        assert T.outcome(5, 4, dl=k) == ("Villain", "强制获胜", 6 + 2 * k)
    # Hero 赢的步数：2a − 1（b > ⌊a²/4⌋）或 2a + 1
    for a in range(2, 7):
        for b in range(max(a, 2 * a - 3), 14):
            h = T.solve(a, b)["H"][T.start("H")]
            assert h == (2 * a - 1 if b > a * a // 4 else 2 * a + 1)
