import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import brokenstick as B  # noqa: E402


def test_exact_value():
    assert abs(B.EXACT_LONGER - (2 * math.log(2) - 1)) < 1e-15
    assert abs(B.integrate_check() - B.EXACT_LONGER) < 1e-9


def test_simulated_variants():
    for k, v in B.EXACT.items():
        assert abs(B.simulate(k, n=400_000, seed=1) - v) < 0.004, k
