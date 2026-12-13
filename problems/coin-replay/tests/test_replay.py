import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import replay as R  # noqa: E402


def test_values():
    assert R.ev_once(5)[0] == 5 and R.ev_one_free_replay(5)[0] == F(15, 2)
    assert [R.ev_threshold(m) for m in range(5)] == [5, 9, 12, 13, 10]
    assert R.best_threshold(5) == (3, 13) and R.best_threshold(100) == (7, 673)
    assert abs(R.value_iteration(5) - 13) < 1e-6 and abs(R.value_iteration(100) - 673) < 1e-3
    assert abs(R.simulate(3, 5, 1, 60000, 1) - 13) < 0.3
