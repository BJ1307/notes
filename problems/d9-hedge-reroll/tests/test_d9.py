import sys
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import d9  # noqa: E402


def test_moments_quotes_and_sizes():
    assert d9.E(d9.X) == 5 and d9.var(d9.X) == Fr(20, 3)
    assert d9.E(d9.SQ) == Fr(95, 3) and d9.var(d9.SQ) == Fr(6308, 9) and d9.E(d9.D) == Fr(20, 9)
    assert d9.kelly_size(1, d9.var(d9.X)) == 15                       # 半 Kelly 7.5 → 7 份
    assert d9.kelly_size(4, d9.var(d9.SQ)) < 1                        # X² 市场只能 1 份


def test_hedges():
    assert d9.hedge_ratio(d9.SQ, d9.X) == 10 and d9.residual_var(d9.SQ, d9.X) == Fr(308, 9)
    r = lambda x: Fr((x - 5) ** 2)  # noqa: E731
    assert d9.hedge_ratio(r, d9.D) == Fr(30, 7) and d9.residual_var(r, d9.D) == Fr(52, 21)
    v, hx, hd = d9.residual_var(d9.SQ, d9.X, d9.D)
    assert (v, hx, hd) == (Fr(52, 21), 10, Fr(30, 7))


def test_rerolls():
    short = lambda x: d9.book(x, sq=-1, sq_price=36)  # noqa: E731
    v, keep, n = d9.reroll_value(short, 10)
    assert (v, keep, n) == (17, [1, 2, 3, 4, 5], Fr(4, 5))
    ups = d9.upfront_values(short)
    assert max(range(4), key=lambda k: ups[k] - 10 * k) == 1         # 事先买：买 1 次
    hedged = lambda x: d9.book(x, sq=-1, sq_price=36, nx=10, x_price=Fr(51, 10), nd=4, d_price=Fr(23, 10))  # noqa: E731
    assert d9.reroll_value(hedged, 10)[1] == list(range(1, 10))      # 对冲好了：从不重掷
    best = max(range(0, 25), key=lambda n: d9.log_plan(n)[0])
    assert 13 <= best <= 17


def test_extensions():
    from fractions import Fraction as Fr
    hedged = lambda x: d9.book(x, sq=-1, sq_price=36, nx=10, x_price=Fr(51, 10), nd=4, d_price=Fr(23, 10))
    v, _, _ = d9.reroll_value(hedged, 10)
    assert v == d9.E(hedged)                          # 均值减最差值 2.22 < 10：从不重掷
    only_x = lambda x: d9.book(x, sq=-1, sq_price=36, nx=10, x_price=Fr(51, 10))
    assert d9.reroll_value(only_x, 10)[0] == d9.E(only_x) and d9.reroll_value(only_x, 5)[0] > d9.E(only_x)
