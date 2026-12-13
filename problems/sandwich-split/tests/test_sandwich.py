import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import sandwich as S  # noqa: E402


def test_constructions():
    assert S.check(S.D_3_5, 3, 5) == (True, F(5, 12))
    assert S.check(S.D_5_3, 5, 3) == (True, F(1, 4))
    assert S.check(S.D_3_7, 3, 7) == (True, F(5, 12))
    assert S.check(S.D_5_4, 5, 4)[0] and S.check(S.dual(S.D_5_4, 5, 4), 4, 5)[0]
    assert S.check(S.dual(S.D_3_5, 3, 5), 5, 3)[0]


def test_rule_shape():
    bad = {(n, k) for n in range(2, 11) for k in range(2, 11) if not S.rule(n, k)}
    assert (3, 4) in bad and (4, 3) in bad and (2, 9) in bad and (9, 2) in bad
    assert all(S.rule(n, k) == S.rule(k, n) for n in range(1, 11) for k in range(1, 11))


def test_milp_small():
    for n, k in ((3, 4), (4, 3), (3, 5), (2, 3)):
        v, _ = S.max_min_piece(n, k, 30)
        assert (v > 1 / n + 1e-4) == S.rule(n, k)
