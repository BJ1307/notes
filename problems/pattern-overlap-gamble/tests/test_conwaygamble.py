import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import conwaygamble as C  # noqa: E402


def test_formula_matches_states():
    for L in range(1, 7):
        for w in C.all_patterns(L):
            assert C.conway_expected(w) == C.expected_by_states(w)


def test_examples():
    assert C.overlaps("HTH") == [1, 3] and C.overlaps("HHT") == [3]
    assert [C.conway_expected(w) for w in ("HT", "HH", "HHT", "HTH", "HHH", "HTHT")] == [4, 6, 8, 10, 14, 20]
    assert C.conway_expected("HTH", {"H": F(2, 3), "T": F(1, 3)}) == F(33, 4)
    alpha = {c: F(1, 26) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    assert C.conway_expected("ABRACADABRA", alpha) == 26 ** 11 + 26 ** 4 + 26


def test_gamblers_payout():
    T, final, _ = C.gamblers("THHTH", "HTH")
    assert T == 5 and final == [0, 0, 8, 0, 2]
    T, final, _ = C.gamblers("TTHHTHHH", "HHH")
    assert T == 8 and sorted(v for v in final if v) == [2, 4, 8]
