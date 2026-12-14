import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import mcpi as M  # noqa: E402
import mcpi_exam as E  # noqa: E402


def test_sd_formula():
    assert abs(M.SD1 - math.sqrt(math.pi * (4 - math.pi))) < 1e-12
    r = M.repeat(10000, R=4000)
    assert abs(r.mean() - math.pi) < 0.002 and abs(r.std() / (M.SD1 / 100) - 1) < 0.05


def test_exam_estimate_and_se():
    est, se = E.estimate_pi(200000, seed=2)
    assert abs(est - math.pi) < 4 * se and abs(se - M.SD1 / math.sqrt(200000)) < 2e-4


def test_variance_reduction():
    assert abs(M.SD_CURVE ** 2 - (32 / 3 - math.pi ** 2)) < 1e-12
    est, se = M.curve_estimator(200000, seed=3, antithetic=True)
    assert abs(est - math.pi) < 5 * se
    assert M.antithetic_sd_per_point() < 0.6 * M.SD_CURVE
    assert M.n_needed(1e-3) == math.ceil((1.96 * M.SD1 / 1e-3) ** 2)
