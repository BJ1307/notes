import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import secretary as S  # noqa: E402


def test_classical():
    assert S.best_k(3) == (1, F(1, 2)) and S.best_k(4) == (1, F(11, 24))
    assert S.best_k(10) == (3, F(3349, 8400))
    assert abs(S.success_float(10000, 100) - 0.0461) < 1e-3


def test_rank_payout():
    assert S.rank_dp(3)[0] == F(7, 3)
    assert S.rank_dp(10)[1] == [0, 0, 0, 1, 1, 2, 2, 3, 5, 10]
    assert abs(S.rank_dp_float(100)[0] - float(S.rank_dp(100)[0])) < 1e-9
    assert abs(10000 - S.rank_dp_float(10000)[0] - 2.865) < 0.01
    assert abs(S.classical_expected_rank_float(100, 37) - 81.171) < 0.01
    assert abs(S.classical_expected_rank_float(10000, 100) - 9901.49) < 0.01
