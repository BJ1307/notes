import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import connectk as C  # noqa: E402
import connectk_exam as E  # noqa: E402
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
    assert play_all(3, [0, 0, 2, 2, 1, 5, 1])[:2] == ("B", 7)           # 高处的横线


def test_incremental_matches_full_scan():
    for diag in (False, True):
        for mode in ("bottom", "top"):
            assert C.check_incremental(150, 3, 6, diag, mode) > 0
            assert C.check_incremental(100, 4, 7, diag, mode, seed=5) > 0


def random_moves(rng, width, n):
    return [rng.randrange(width) - width // 2 for _ in range(n)]


def test_exam_versions_match_full_python():
    exe_exam = cpprun.compile_cpp(str(HERE.parent / "code" / "connectk_exam.cpp"))
    exe_full = cpprun.compile_cpp(str(HERE.parent / "code" / "connectk.cpp"))
    rng = random.Random(7)
    for _ in range(150):
        k = rng.choice([2, 3, 4])
        moves = random_moves(rng, 6, 120)
        w, i, _ = play_all(k, moves)
        play = E.make(k)
        res = None
        for j, x in enumerate(moves, 1):
            res = play(x)
            if res:
                break
        assert (res, j) == (w, i) or (w is None and res is None)
        want = [w, str(i)] if w else ["none", str(len(moves))]
        args = [str(k)] + [str(m) for m in moves]
        assert cpprun.run(exe_exam, " ".join(args) + "\n").split() == want
        out = subprocess.run([str(exe_full)] + args, capture_output=True, text=True, check=True).stdout.split()
        assert out == want
