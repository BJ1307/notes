import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import coprime as G  # noqa: E402
import cpprun  # noqa: E402


def test_game():
    assert G.to_move_wins() and G.winning_first_moves() == [5, 6, 12, 18, 24, 25]
    assert G.remaining_after(6) == [5, 7, 11, 13, 17, 19, 23, 25, 29]
    assert len(G.remaining_after(30)) == 7 and G.to_move_wins(G.PF[30])     # 说 30 输
    for n in G.remaining_after(5):                                            # 先说 5 后的“保持偶数”应对
        used = G.PF[5] | G.PF[n]
        assert G.winning_replies(used)


def test_cpp():
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "coprime.cpp"))
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    assert out[:2] == ["first_wins", "1"] and list(map(int, out[3:])) == G.winning_first_moves()
