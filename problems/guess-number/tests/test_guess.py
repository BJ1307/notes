import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import guess as G  # noqa: E402


def test_uniform():
    cost, roots = G.optimal([F(1, 11)] * 11)
    assert cost[(1, 11)] == 3 and roots[(1, 11)] == [4, 5, 6, 7, 8]
    assert all(G.uniform_total(m) == G.level_bound(m) for m in range(1, 40))
    assert G.level_bound(100) == 580 and G.level_bound(10) == 29
    fg = G.first_guess_costs([F(1, 11)] * 11)
    assert fg[3] == fg[9] == F(35, 11) and fg[1] == F(40, 11)


def test_skewed():
    p = G.skewed()
    cost, roots = G.optimal(p)
    assert cost[(1, 11)] == F(68, 25) and roots[(1, 11)] == [4, 5]
    assert cost[(1, 3)] == F(7, 10) and cost[(5, 11)] == F(51, 50)
    fg = G.first_guess_costs(p)
    assert fg[1] == F(137, 50) and fg[6] == F(139, 50)
    assert roots[(1, 3)] == [1] and roots[(1, 4)] == [1] and roots[(2, 4)] == [3]
    assert G.threshold() == F(7, 17)
    assert abs(G.simulate(p, roots, games=20000, seed=4) - 2.72) < 0.03


def test_variants():
    assert [G.hot_at(k)[0] for k in (1, 2, 3, 4, 6)] == [F(68, 25), F(64, 25), F(61, 25), F(58, 25), F(58, 25)]
    assert G.hot_at(2)[1] == [2] and G.hot_at(6)[1] == [6]
    assert G.no_info_cost([F(1, 11)] * 11) == 6 and G.no_info_cost(G.skewed()) == F(43, 10)
    q = F(42, 100)
    assert G.first_guess_costs(G.skewed(q))[1] == q + (1 - q) / 10 * 39
