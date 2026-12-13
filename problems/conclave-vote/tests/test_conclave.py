import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import conclave as C  # noqa: E402


def test_big_conclave():
    p = float(C.big_p())
    assert abs(1 / p - 8433.16) < 1
    assert abs(C.expected_days(p) - 2109.4) < 1
    pn, z = C.normal_p()
    assert abs(z - 3.815) < 1e-3 and abs(C.expected_days(pn) - 1839) < 2


def test_small_conclaves():
    assert C.small_win() == F(5, 243)
    w3, e3, s3, E3, E2, w2 = C.elimination_chain()
    assert (w3, e3, s3) == (F(5, 243), F(112, 729), F(602, 729))
    assert w2 == F(37, 128) and E2 == F(128, 37) and E3 == F(41309, 4699)
    assert abs(C.elimination_days() - 3.331) < 0.01 and abs(C.elimination_days(1, 1) - float(E3)) < 1e-9
