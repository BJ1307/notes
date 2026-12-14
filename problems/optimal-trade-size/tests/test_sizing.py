import sys
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import sizing as S  # noqa: E402

BP = S.BP
ARGS = dict(mu=15 * BP, c=1 * BP, sigma=50 * BP, sigma_d=100 * BP * sqrt(6.5), V=2e8, eta=0.5)


def test_horizon_vol():
    assert abs(S.horizon_vol(100 * BP, 60, 15) - 50 * BP) < 1e-15


def test_mean_var_matches_numeric():
    for lam in [1e-6, 1e-5]:
        r = minimize_scalar(lambda X: -(X * 15 * BP - 0.5 * lam * X ** 2 * (50 * BP) ** 2), bounds=(0, 1e9), method="bounded",
                            options={"xatol": 1e-3})
        assert abs(r.x / S.x_mean_var(15 * BP, 50 * BP, lam) - 1) < 1e-4


def test_optimal_with_impact_matches_numeric():
    for lam in [0.0, 1e-7, 1e-6, 1e-5]:
        x = S.x_optimal(lam=lam, **ARGS)
        r = minimize_scalar(lambda X: -S.objective(X, lam=lam, **ARGS), bounds=(0, 5e7), method="bounded", options={"xatol": 1e-2})
        assert abs(r.x - x) / max(x, 1) < 1e-4


def test_two_thirds_rule_without_risk_aversion():
    x = S.x_optimal(lam=0.0, **ARGS)
    per_dollar_impact = S.impact_cost(x, ARGS["sigma_d"], ARGS["V"], ARGS["eta"]) / x
    assert abs(per_dollar_impact / (ARGS["mu"] - ARGS["c"]) - 2 / 3) < 1e-9


def test_latent_book_square_root():
    Q = np.logspace(3, 7, 9)
    imp = np.array([S.latent_book_impact(q, L=10.0) for q in Q])
    slope = np.polyfit(np.log(Q), np.log(imp), 1)[0]
    assert abs(slope - 0.5) < 0.01
    assert abs(S.latent_book_impact(1e6, 10.0) / sqrt(2 * 1e6 / 10.0) - 1) < 0.01


def test_lambda_for_target_vol():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((5, 5)); Sig = A @ A.T / 5 + np.eye(5) * 0.1; mu = rng.standard_normal(5) * 0.1
    sr = sqrt(mu @ np.linalg.solve(Sig, mu))
    lam = S.lambda_for_target_vol(sr, 0.1)
    w = np.linalg.solve(Sig, mu) / lam
    assert abs(sqrt(w @ Sig @ w) - 0.1) < 1e-12


def test_closed_form_and_impact_share():
    from sizing import x_optimal, x_optimal_closed, impact_share, BP
    from math import sqrt
    A = dict(mu=15 * BP, c=1 * BP, sigma=50 * BP, sigma_d=100 * BP * sqrt(6.5), V=2e8, eta=0.5)
    for lam in (0.0, 1e-7, 1e-6, 1e-5):
        assert abs(x_optimal(lam=lam, **A) / x_optimal_closed(lam=lam, **A) - 1) < 1e-9
    for beta in (0.25, 0.5, 1.0, 2.0):
        assert abs(impact_share(beta) - 1 / (1 + beta)) < 1e-4
