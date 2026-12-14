import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import sigpower as P  # noqa: E402


def test_size_and_power():
    assert abs(P.monte_carlo(100, 0.0, reps=2000)["reject"] - 0.05) < 0.015
    for n, rho in [(100, 0.2), (400, 0.1)]:
        mc = P.monte_carlo(n, rho, reps=2000)
        assert abs(mc["reject"] - P.power_exact(n, rho)) < 0.03
        assert abs(P.power_normal(n, rho) - P.power_exact(n, rho)) < 0.015


def test_winners_curse_and_formulas():
    low = P.monte_carlo(100, 0.1, reps=2000)
    assert low["mean_abs_b_sig"] > 2 * low["b_true"]                 # 检验力低时，显著的估计被夸大
    high = P.monte_carlo(1000, 0.2, reps=500)
    assert abs(high["mean_abs_b_sig"] / high["b_true"] - 1) < 0.05
    n = P.n_needed(P.sqrt(0.01))
    assert abs(P.power_normal(n, P.sqrt(0.01)) - 0.80) < 0.005
    ex = P.big_n_example()
    assert ex["R2"] < 0.001 and ex["t"] > 5
    assert abs(P.min_significant_r2(100_000) - 3.84e-5) < 1e-7




def test_autocorr_inflates_size():
    rate, theory, neff = P.autocorr_size(n=500, phi=0.5, reps=3000)
    assert abs(theory - 0.129) < 0.005 and abs(rate - theory) < 0.025 and neff == 300
