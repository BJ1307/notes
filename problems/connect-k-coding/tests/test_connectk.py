import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import connectk as C  # noqa: E402
import cpprun  # noqa: E402


def play_all(k, moves, tie_rule="mover"):
    g = C.Game(k, tie_rule)
    for i, x in enumerate(moves, 1):
        w = g.play(x)
        if w:
            return w, i, g
    return None, len(moves), g


def test_rules():
    assert play_all(3, [0, 1, 0, 1, 0])[:2] == ("B", 5)                 # 竖着 3 个
    w, i, g = play_all(2, [9, 0, 0, 1, 1])                               # 一次插入让两人同时连成
    assert (w, i) == ("B", 5) and g.lines_through(1) == {"B", "W"}
    assert play_all(2, [9, 0, 0, 1, 1], "draw")[0] == "draw"
    w, i, _ = play_all(3, [0, 5, 1, 6, 2])                               # 横着 3 个
    assert (w, i) == ("B", 5)


def test_cpp_matches():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "connectk.cpp"))
    for k, moves in ((3, [0, 1, 0, 1, 0]), (2, [9, 0, 0, 1, 1]), (3, [0, 5, 1, 6, 2])):
        out = subprocess.run([str(exe), str(k)] + [str(m) for m in moves], capture_output=True, text=True, check=True).stdout.split()
        w, i, _ = play_all(k, moves)
        assert out == [w, str(i)]
