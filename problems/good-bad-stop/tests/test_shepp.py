import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import shepp as S  # noqa: E402


def test_small_and_26():
    assert S.value(3, 2) == F(3, 2) and S.value(2, 2) == F(2, 3)
    assert S.value(1, 1) == F(1, 2) and S.value(2, 1) == F(4, 3) and S.value(1, 2) == 0
    assert S.value(3, 1) == F(9, 4)
    assert abs(float(S.value(26, 26)) - 2.624475548993925) < 1e-12
    assert all(g <= b for g, b in S.stop_set(26, 26))          # 好球多于坏球时从不停
    assert list(S.stop_set(3, 2)) == [(1, 2)]


def test_extensions():
    for g in range(1, 9):
        assert S.value(g, 1) == S.one_bad(g)
    assert all(S.value(1, b) == 0 for b in range(2, 7))
    V = S.float_table(60)
    for g in range(0, 15):
        for b in range(0, 15):
            assert abs(V[g, b] - float(S.value(g, b))) < 1e-12
    assert abs(V[26, 26] - 2.624475548993925) < 1e-12
    r = [x for _, x in S.boundary_ratio(400)]
    assert all(0.6 < x < 0.95 for x in r)
