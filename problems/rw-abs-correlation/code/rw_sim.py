import numpy as np


def corr_abs(n_max, paths, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(paths)
    y = np.zeros(paths)
    out = np.empty(n_max)
    for n in range(n_max):
        theta = rng.uniform(0.0, 2 * np.pi, paths)
        x += np.cos(theta)
        y += np.sin(theta)
        out[n] = np.corrcoef(np.abs(x), np.abs(y))[0, 1]
    return out
