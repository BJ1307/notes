import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import patterncount as C  # noqa: E402
import waitstates as WS  # noqa: E402

VAR10 = {"HHT": F(15, 32), "HTT": F(15, 32), "THH": F(15, 32), "TTH": F(15, 32),
         "HTH": F(27, 32), "THT": F(27, 32), "HHH": F(55, 32), "TTT": F(55, 32)}


def test_counts_mean_and_variance():
    assert C.count("HHHH", "HHH") == 2 and C.count("THHHHTHTHH", "HTH") == 2
    for w in WS.all_patterns(3):
        d = C.exact_dist(w, 10)
        m, v = C.moments(d)
        assert m == 1 and v == VAR10[w] == C.var_formula(w, 10)
        # 0 次的概率 = 等待超过 10 次的概率
        assert d[0] == 1 - sum(WS.wait_dist(w, 10))
        assert C.wait_formula(w) == WS.expected_wait(w)[0]


def test_variance_formula_other_lengths():
    for w in ["HH", "HT", "HTHT", "HHTT", "HHHT"]:
        for n in (5, 9):
            assert C.moments(C.exact_dist(w, n))[1] == C.var_formula(w, n)


def test_gap_identity():
    for w in WS.all_patterns(3):
        m, v = C.gap_moments(w)
        et = float(C.wait_formula(w))
        assert abs(m - 8) < 1e-6 and abs(v - 8 * (2 * et - 13)) < 1e-5
    assert abs(C.wait_moments("HHH")[1] - 142) < 1e-5 and abs(C.wait_moments("HTH")[1] - 58) < 1e-5


def test_simulation():
    sim = C.simulate_counts(["HHT", "HTH", "HHH"], reps=40000, seed=3)
    for w, (m, v) in sim.items():
        assert abs(m - 1) < 0.03 and abs(v - float(VAR10[w])) < 0.06
