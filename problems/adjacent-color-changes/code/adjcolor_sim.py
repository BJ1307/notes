import numpy as np


def simulate(n=10, m=10, M=100_000, seed=0):
    rng = np.random.default_rng(seed)
    boxes = np.array([0] * n + [1] * m)
    rows = rng.permuted(np.tile(boxes, (M, 1)), axis=1)
    C = (rows[:, 1:] != rows[:, :-1]).sum(axis=1)
    mean = C.mean()
    se = C.std(ddof=1) / np.sqrt(M)
    theory = 2 * n * m / (n + m)
    z = (mean - theory) / se
    return mean, se, (mean - 1.96 * se, mean + 1.96 * se), z


if __name__ == "__main__":
    print(simulate())
