import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import choco_exam as E  # noqa: E402
import choconim as C  # noqa: E402


def test_two_boxes_and_move():
    assert C.check_two_boxes(25)
    assert E.winning_move(5, 5) is None and E.winning_move(10, 7) == (0, 3) and E.winning_move(0, 4) == (1, 4)


def test_xor_rule_and_misere():
    assert C.check_xor(5, 3)
    p = C.misere_two_boxes(10)
    assert p == [(0, 1)] + [(k, k) for k in range(2, 11)]


def test_mirror_strategy_wins():
    import random
    rng = random.Random(0)
    for _ in range(200):
        m, n = rng.randint(0, 30), rng.randint(0, 30)
        if m == n:
            continue
        last, s = C.mirror_game(m, n, [rng.randint(0, 1) for _ in range(200)])
        assert s == [0, 0] and last == 0
