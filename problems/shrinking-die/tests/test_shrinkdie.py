import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import shrinkdie as D  # noqa: E402


def test_k20_and_k5():
    rows = D.backward(100, 20)
    assert [t for _, t, _ in rows] == [48, 35, 22, 11, 1]
    assert [v for _, _, v in rows][::-1][:2] == [F(21, 2), F(87, 4)]
    assert abs(float(rows[0][2]) - 61.603309375) < 1e-12
    r5 = D.backward(100, 5)
    assert abs(float(r5[0][2]) - 75.6724) < 1e-4 and r5[0][1] == 72 and abs(float(r5[1][2]) - 71.4541) < 1e-4
    assert abs(D.continuous(100, 5) + 0.5 - 75.6738) < 1e-3
    assert abs(D.approx(100, 1) - float(D.value(100, 1))) < 0.2
    assert abs(D.approx(95, 5) - 72.178) < 1e-3


def test_extensions():
    assert D.backward_faces([100, 80, 60, 40, 20]) == D.backward(100, 20)
    r1 = D.backward_faces([100, 80, 60, 40, 20], 1)
    assert r1[3] == (40, 10, F(8605, 400)) and [t for _, t, _ in r1[:-1]] == [47, 33, 21, 10]
    up = D.backward_faces([20, 40, 60, 80, 100])
    assert up[3] == (80, 51, F(4490, 80)) and up[0][2] == up[2][2] and abs(float(up[0][2]) - 56.2833) < 1e-4
    assert up[0][1] > 20 and up[1][1] > 40                      # 前两颗一定重掷
