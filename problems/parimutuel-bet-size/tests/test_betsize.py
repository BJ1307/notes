import subprocess
import sys
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import betsize as B  # noqa: E402

H = Fr(1, 2)


def test_one_and_five_dollars():
    assert B.outcomes(Fr(1), 3, 7, H) == (Fr(11, 4), Fr(7, 4), -1, Fr(3, 8))
    assert B.outcomes(Fr(5), 3, 7, H) == (Fr(75, 8), Fr(35, 8), -5, Fr(-5, 16))
    assert B.own_price(Fr(1), 3, 7) == Fr(4, 11) and B.own_price(Fr(5), 3, 7) == Fr(8, 15)


def test_price_form_and_breakeven():
    for k in range(1, 40):
        x = Fr(k, 4)
        assert B.ev_by_price(x, 3, 7, H) == B.outcomes(x, 3, 7, H)[3]
        assert (B.outcomes(x, 3, 7, H)[3] > 0) == (x < B.breakeven(3, 7, H))
    assert B.breakeven(3, 7, H) == 4


def test_dollar_by_dollar():
    assert B.dollar_by_dollar(3, 7, H, 5) == [Fr(3, 8), Fr(1, 40), Fr(-3, 20), Fr(-1, 4), Fr(-5, 16)]


def test_depth_dominates_state_by_state_and_scales():
    for k in range(1, 40):
        x = Fr(k, 4)
        shallow, deep = B.outcomes(x, 3, 7, H), B.outcomes(x, 30, 70, H)
        assert deep[1] > shallow[1] and deep[2] == shallow[2]          # 赢了赚得更多，输了亏得一样
        assert B.outcomes(10 * x, 30, 70, H)[3] == 10 * shallow[3]     # 一次齐次：池子和金额都乘 10，期望乘 10
    assert B.outcomes(Fr(1), 30, 70, H)[3] == Fr(39, 62) and B.outcomes(Fr(5), 30, 70, H)[3] == Fr(5, 2)


def test_cpp_matches():
    import cpprun
    exe = cpprun.compile_cpp(str(HERE.parent / "code" / "betsize.cpp"))
    out = subprocess.run([str(exe), "0.5", "1", "5"], capture_output=True, text=True, check=True).stdout.split("\n")
    r1, r5 = [list(map(float, line.split())) for line in out[1:3]]
    assert abs(r1[2] - 0.375) < 1e-9 and abs(r5[2] + 5 / 16) < 1e-9 and abs(r5[4] - 2.5) < 1e-9
