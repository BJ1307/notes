import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import paint as P  # noqa: E402


def test_eight_and_twentyone():
    assert P.guaranteed_hit(8) == [(2, 2, 2, 2)]
    assert sorted(P.guaranteed_miss(8)) == [(4, 4), (8,)]
    assert P.min_positive(8) == (F(1, 4), (5, 3))
    assert P.p_hit((7, 1)) == F(1, 4) + F(1, 1024)
    assert P.p_hit((6, 2)) == F(13, 32) and P.p_hit((3, 3, 2)) == F(73, 243)
    assert P.best(21) == (F(2, 3) + F(1, 3 ** 10), (10, 10, 1))
    assert abs(float(P.p_hit((5, 5, 5, 5, 1))) - 0.64154) < 1e-5
    assert len(P.table(8)) == 20


def test_extensions():
    assert P.p_hit((2, 2, 1, 1, 1, 1)) == F(3, 4) + F(1, 4) * F(1, 3) ** 10 == F(44287, 59049)
    assert abs(float(P.p_hit((3, 1, 1, 1, 1, 1))) - 0.75) < 2e-5
    ok = []
    for S in range(1, 31):
        if P.guaranteed_hit(S):
            ok.append(S)
    expect = [S for S in range(1, 31) if S <= 6 or (S % 2 == 0 and S <= 12) or (S % 5 == 0 and S <= 30)]
    assert ok == expect
    for S in range(1, 31):
        for k in P.guaranteed_hit(S):
            assert len(set(k)) == 1 and 10 % k[0] == 0
