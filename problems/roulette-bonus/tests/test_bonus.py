import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import bonus as B  # noqa: E402


def test_edges_and_baselines():
    assert abs(B.edge(1) - 0.10) < 1e-12 and abs(B.edge(2) - 0.125) < 1e-12
    assert abs(B.small_bets_value(1) - 1000) < 1e-9 and abs(B.small_bets_value(2) - 950) < 1e-9


def test_bold_is_optimal_by_dp():
    for g, val in ((1, 1044.0), (2, 1045.0)):
        assert abs(B.bold_value(g) - val) < 1e-9
        v, curve = B.solve((g,), unit=10)
        assert abs(v - val) < 1e-9
        assert max(curve, key=curve.get) == 1200
        assert all(c <= val + 1e-9 for c in curve.values())


def test_split_formulas():
    _, c1 = B.solve((1,), unit=10)
    _, c2 = B.solve((2,), unit=10)
    assert abs(B.first_bet_alternatives() - 1024.2) < 1e-9
    assert abs(c1[600] - 1024.2) < 1e-9 and abs(c2[600] - 1040.25) < 1e-9


def test_variants():
    assert abs(B.solve((1, 2), unit=10)[0] - 1046) < 1e-9
    assert abs(B.solve((1,), req=3000, unit=20)[0] - 999) < 1e-9
    assert abs(B.solve((1,), start=1400, unit=20)[0] - 1233) < 1e-9
    assert abs(B.solve((1,), req=1200, unit=20)[0] - 1080) < 1e-9
    assert abs(B.solve((1,), start=1000, unit=20)[0] - 855) < 1e-9
    assert abs(B.solve((1,), unit=20, cap=100)[0] - 1000.4931940049) < 1e-6
