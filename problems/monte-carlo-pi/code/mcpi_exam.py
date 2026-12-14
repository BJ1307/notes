import numpy as np


def estimate_pi(n, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.random(n), rng.random(n)
    hit = (x * x + y * y <= 1.0)
    p = hit.mean()
    return 4 * p, 4 * np.sqrt(p * (1 - p) / n)
