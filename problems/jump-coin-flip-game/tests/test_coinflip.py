import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import coinflip as C  # noqa: E402


def test_brute_force_matches_parity():
    for n in range(1, 15):
        for k in range(1, n + 1):
            assert C.first_player_wins(n, k) == C.parity_prediction(n, k)


def test_special_class_and_random_play():
    assert len(C.special_class(2025, 50)) == 40 and not C.parity_prediction(2025, 50)
    for n, k in ((60, 7), (90, 4), (120, 13)):
        m = C.random_play(n, k, seed=1)
        assert m % 2 == (n // k) % 2


def test_binary_value_decreases():
    s = (1, 1, 1, 1)
    t = C.apply(s, 0, 3)
    assert C.binary_value(t) < C.binary_value(s)
