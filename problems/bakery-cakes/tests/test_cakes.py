import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parents[2] / "shared"))
import cakes as C  # noqa: E402


def test_small_orders():
    V, best = C.solve(3)
    assert V[1] == 20 and best[1] == 1
    assert V[2] == F(170, 7) and best[2] == 3
    assert C.x1_bake_two() == F(70, 3)
    cmp = C.x2_compare()
    assert cmp[2] == F(80, 3) and cmp[3] == F(170, 7) and cmp[4] == 28 and min(cmp, key=cmp.get) == 3


def test_big_orders():
    Vf, bf = C.solve(100, exact=False)
    Vn, bn = C.solve_np(3000)
    assert abs(Vn[100] - Vf[100]) < 1e-6 and bn[100] == bf[100] == 174
    assert abs(Vn[100] - 46.0014) < 1e-3
    assert abs((Vn[2900] - Vn[2700]) / 200 - 8.5e-4) < 0.5e-4          # V'(2800) 约 8.5e-4
    z, sigma, approx = C.first_batch_paper(10**6, 1e-3)
    assert abs(z - 3.99) < 0.02 and abs(2 * z * sigma - 5640) < 10      # 纸笔：少烤约 5,640
    z100 = C.z_for(0.4)
    assert abs(z100 - 2.2) < 0.05


def test_extensions():
    for c in (1, 4, 5, 10, 19, 20, 30, 60):
        V, b = C.solve_pc(1, c=c)
        assert V[1] == min(C.x1_formula(n, c) for n in range(1, 13))
        assert C.x1_formula(2, c) == F(40 + c, 3) and C.x1_formula(3, c) == F(80 + 5 * c, 7)
    assert [C.solve_pc(1, c=c)[1][1] for c in (4, 6, 19, 21)] == [3, 2, 2, 1]
    assert C.x1_formula(2, 20) == 20 and C.x1_formula(3, 5) == C.x1_formula(2, 5)
    assert C.solve_pc(2)[0][2] == F(170, 7)
    assert C.x1_two_vs_one(F(217, 500)) < 0 < C.x1_two_vs_one(F(11, 25))
    for p in (F(3, 10), F(2, 5), F(43, 100)):
        assert C.solve_pc(1, p=p)[1][1] == 2
    assert C.solve_pc(1, p=F(1, 2))[1][1] == 1
