import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import nointercept as N  # noqa: E402


def test_toy_and_formula():
    x, y = N.toy()
    assert abs(N.fit_origin(x, y) - 6 / 14) < 1e-15 and abs(N.fit_ols(x, y)) < 1e-15
    assert abs(N.bias_population(3, 2, 1) - 1.2) < 1e-15


def test_monte_carlo_bias():
    o = N.mc_fixed_x(reps=4000)
    assert abs(o["origin_mean"] - o["formula"]) < 4 * o["origin_se"]
    assert abs(o["ols_mean"] - 1) < 4 * o["ols_se"]


def test_centered_x_is_unbiased():
    rng = np.random.default_rng(3)
    x = rng.normal(size=100); x -= x.mean()
    assert abs(N.bias_given_x(x, 5.0)) < 1e-12
