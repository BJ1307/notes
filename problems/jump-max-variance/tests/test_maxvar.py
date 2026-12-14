import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import maxvar as M  # noqa: E402


def test_random_distributions_under_bound():
    R = M.random_distributions(k=1500)
    assert (R[:, 1] <= M.bhatia_davis(R[:, 0]) + 1e-12).all() and R[:, 1].max() <= 1


def test_optimizer_finds_two_point():
    v, p = M.maximize_on_grid(grid=np.linspace(-1, 1, 11), starts=5)
    assert abs(v - 1) < 1e-6
    assert set(p) == {-1.0, 1.0} and all(abs(q - 0.5) < 1e-4 for q in p.values())
