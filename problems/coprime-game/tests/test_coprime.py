import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import coprime as G  # noqa: E402


def test_game():
    assert G.to_move_wins() and G.winning_first_moves() == [5, 6, 12, 18, 24, 25]
    assert G.remaining_after(6) == [5, 7, 11, 13, 17, 19, 23, 25, 29]
    assert len(G.remaining_after(30)) == 7 and G.to_move_wins(G.PF[30])     # 说 30 输
    assert G.winning_replies(G.PF[2]) == [3, 9, 27] and G.winning_replies(G.PF[10]) == [21]
    assert G.winning_replies(G.PF[6]) == []
    assert not G.to_move_wins(G.PF[2] | G.PF[3])                             # 说 2、对手说 3：你必败
    assert G.to_move_wins(G.PF[2] | G.PF[21])                                # 对手说 21：你必胜
    for n in G.remaining_after(5):                                            # 先说 5 后的“保持偶数”应对
        used = G.PF[5] | G.PF[n]
        assert G.winning_replies(used)


def test_extensions():
    assert G.game_n(30) == (True, [5, 6, 12, 18, 24, 25])
    second = [N for N in range(2, 35) if not G.game_n(N)[0]]
    assert second == [3, 4, 17, 18, 23, 24, 25, 26, 27, 28]
    for N in range(31, 35):
        assert G.game_n(N)[1] == [30]
    for N in (11, 12):
        assert 2 in G.game_n(N)[1]
    assert G.game_n(30, misere=True) == (True, [30])
