import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import digits as G  # noqa: E402


def test_digit_counts():
    for (b, e), d in {(9, 999): 954, (99, 99): 198, (999, 9): 27, (9, 99): 95, (2, 100): 31}.items():
        assert G.digits_exact(b, e) == d == G.digits_by_log(b, e)
    assert G.digits_exact(9, 21) == 21 == G.digits_exact(9, 22)


def test_posterior():
    assert abs(G.posterior_error(0) - 0.01) < 1e-12
    assert G.posterior_error(7) < 0.5 < G.posterior_error(8)
    assert abs(G.buys_to_flip(0.01, 0.3) - 7.42) < 0.01
    assert abs(G.buys_to_flip(0.001, 0.3) - 11.16) < 0.01
