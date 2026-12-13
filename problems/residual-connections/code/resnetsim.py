"""Plain vs residual MLPs in numpy: training, gradient norms, shattered gradients, lesions, paths.

Both networks use the same layers.  Block l maps h -> z = relu(h) @ W[l] + b[l].
Plain: h_next = z.  Residual: h_next = h + z.  Input layer h0 = x @ Win, output relu(hL) @ wout + bout.
"""
import math

import numpy as np


def init(d_in, width, depth, residual, seed=0, branch_var=None):
    """He init for plain blocks; residual branches use variance 2/(width*depth) unless given."""
    rng = np.random.default_rng(seed)
    if branch_var is None:
        branch_var = 2.0 / width / depth if residual else 2.0 / width
    return {
        "residual": residual,
        "Win": rng.normal(0, math.sqrt(1.0 / d_in), (d_in, width)),
        "W": [rng.normal(0, math.sqrt(branch_var), (width, width)) for _ in range(depth)],
        "b": [np.zeros(width) for _ in range(depth)],
        "wout": rng.normal(0, math.sqrt(1.0 / width), width),
        "bout": np.zeros(1),
    }


def forward(P, X, skip=()):
    """Return output and cache.  Blocks listed in `skip` are deleted (h_next = h)."""
    h = X @ P["Win"]
    hs = [h]
    for l, (W, b) in enumerate(zip(P["W"], P["b"])):
        if l in skip:
            hs.append(h)
            continue
        z = np.maximum(h, 0) @ W + b
        h = h + z if P["residual"] else z
        hs.append(h)
    out = np.maximum(h, 0) @ P["wout"] + P["bout"][0]
    return out, hs


def backward(P, X, hs, dout, skip=()):
    """Gradients of sum(dout * out) w.r.t. all parameters, plus dL/dh_l for every l."""
    hL = hs[-1]
    g = {"wout": np.maximum(hL, 0).T @ dout, "bout": np.array([dout.sum()])}
    dh = np.outer(dout, P["wout"]) * (hL > 0)
    dhs = [None] * len(hs)
    dhs[-1] = dh
    gW, gb = [None] * len(P["W"]), [None] * len(P["W"])
    for l in range(len(P["W"]) - 1, -1, -1):
        h = hs[l]
        if l in skip:
            gW[l], gb[l] = np.zeros_like(P["W"][l]), np.zeros_like(P["b"][l])
            dhs[l] = dh
            continue
        gW[l] = np.maximum(h, 0).T @ dh
        gb[l] = dh.sum(0)
        back = (dh @ P["W"][l].T) * (h > 0)
        dh = dh + back if P["residual"] else back
        dhs[l] = dh
    g["W"], g["b"] = gW, gb
    g["Win"] = X.T @ dh
    return g, dhs


def loss(P, X, y, skip=()):
    out, _ = forward(P, X, skip)
    return 0.5 * float(np.mean((out - y) ** 2))


def _flat(P):
    return [P["Win"], *P["W"], *P["b"], P["wout"], P["bout"]]


def _flat_g(g):
    return [g["Win"], *g["W"], *g["b"], g["wout"], g["bout"]]


def train(P, X, y, steps=2000, lr=2e-3, batch=256, seed=0, every=50):
    """Adam on mean squared error.  Returns the list of (step, full-batch training loss)."""
    rng = np.random.default_rng(seed)
    params = _flat(P)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = [(0, loss(P, X, y))]
    for t in range(1, steps + 1):
        idx = rng.choice(len(X), batch, replace=False)
        xb, yb = X[idx], y[idx]
        out, hs = forward(P, xb)
        g, _ = backward(P, xb, hs, (out - yb) / batch)
        for p, gp, mp, vp in zip(params, _flat_g(g), m, v):
            mp *= b1
            mp += (1 - b1) * gp
            vp *= b2
            vp += (1 - b2) * gp * gp
            p -= lr * (mp / (1 - b1 ** t)) / (np.sqrt(vp / (1 - b2 ** t)) + eps)
        if t % every == 0:
            hist.append((t, loss(P, X, y)))
    return hist


def make_data(n=2000, d=8, seed=0):
    """A smooth nonlinear regression target in 8 dimensions, standardized."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, d))
    y = (np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1]) + X[:, 2] * X[:, 3]
         + 0.5 * np.sin(4 * X[:, 4] + X[:, 5]) + np.abs(X[:, 6]) - X[:, 7] ** 2)
    return X, (y - y.mean()) / y.std()


def degradation(depths=(4, 16, 64), steps=1500, seeds=(0, 1, 2), width=32, batch=128):
    """Training-loss curves for plain and residual nets of each depth, and the trained nets."""
    X, y = make_data()
    res, nets = {}, {}
    for residual in (False, True):
        for L in depths:
            curves = []
            for s in seeds:
                P = init(X.shape[1], width, L, residual, seed=s)
                curves.append(train(P, X, y, steps=steps, batch=batch, seed=s))
                nets[(residual, L, s)] = P
            res[(residual, L)] = curves
    return res, nets


def grad_norms_at_init(depth=50, width=64, n=32, seed=0, residual=False, act="relu"):
    """||dL/dh_l|| for each layer l at initialization, one row per input (dL/dout = 1)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 8))
    if act == "relu":
        P = init(8, width, depth, residual, seed=seed)
        _, hs = forward(P, X)
        _, dhs = backward(P, X, hs, np.ones(n))
        return np.array([np.linalg.norm(d, axis=1) for d in dhs]).T
    # plain tanh network with Xavier init, for comparison
    Ws = [rng.normal(0, math.sqrt(1.0 / width), (width, width)) for _ in range(depth)]
    h = X @ rng.normal(0, math.sqrt(1.0 / 8), (8, width))
    hs = [h]
    for W in Ws:
        h = np.tanh(h) @ W
        hs.append(h)
    dh = np.tile(rng.normal(0, math.sqrt(1.0 / width), width), (n, 1)) * (1 - np.tanh(h) ** 2)
    out = [dh]
    for W, h in zip(Ws[::-1], hs[-2::-1]):
        dh = (dh @ W.T) * (1 - np.tanh(h) ** 2)
        out.append(dh)
    return np.array([np.linalg.norm(d, axis=1) for d in out[::-1]]).T


def input_gradient(depth, residual, width=200, seed=0, grid=None):
    """d out / d x along a 1-D grid of scalar inputs.

    The input layer gets a constant second column (a bias); without it a bias-free ReLU net is
    positively homogeneous and its gradient would be constant on each side of 0.
    """
    if grid is None:
        grid = np.linspace(-2, 2, 512)
    P = init(2, width, depth, residual, seed=seed)
    P["Win"] = np.random.default_rng(seed + 100).normal(0, 1, (2, width))
    X = np.column_stack([grid, np.ones_like(grid)])
    _, hs = forward(P, X)
    _, dhs = backward(P, X, hs, np.ones(len(grid)))
    return grid, dhs[0] @ P["Win"][0]


def lag1_corr(g):
    """Correlation between gradients at neighbouring grid points."""
    return float(np.corrcoef(g[:-1], g[1:])[0, 1])


def lesion(P, X, y):
    """Training loss after deleting each block in turn."""
    return np.array([loss(P, X, y, skip={l}) for l in range(len(P["W"]))])


def path_contributions(P, X):
    """Split d out / d h0 by the number of residual branches a path goes through.

    Exact dynamic programme: G[k] sums all paths that use exactly k branches.
    Returns mean ||G[k]|| over inputs for k = 0..L and the mean norm of the full gradient.
    """
    out, hs = forward(P, X)
    L = len(P["W"])
    n, w = hs[0].shape
    G = np.zeros((L + 1, n, w))
    G[0] = np.outer(np.ones(n), P["wout"]) * (hs[-1] > 0)
    for l in range(L - 1, -1, -1):
        branch = np.einsum("knw,vw->knv", G[:-1], P["W"][l]) * (hs[l] > 0)
        G[1:] = G[1:] + branch
    total = G.sum(0)
    return np.linalg.norm(G, axis=2).mean(1), float(np.linalg.norm(total, axis=1).mean())


def sampled_path_norms(P, X, ks, n_paths=40, seed=0):
    """Mean norm of a single path with k branches (random subsets), times C(L, k)."""
    rng = np.random.default_rng(seed)
    _, hs = forward(P, X)
    L = len(P["W"])
    g_top = np.outer(np.ones(len(X)), P["wout"]) * (hs[-1] > 0)
    res = []
    for k in ks:
        vals = []
        for _ in range(n_paths):
            S = set(rng.choice(L, k, replace=False).tolist())
            g = g_top
            for l in range(L - 1, -1, -1):
                if l in S:
                    g = (g @ P["W"][l].T) * (hs[l] > 0)
            vals.append(np.linalg.norm(g, axis=1).mean())
        res.append(np.mean(vals) * math.comb(L, k))
    return np.array(res)


def random_product_norm(L, sigma2, d=200, trials=20, seed=0, residual=True):
    """Average ||prod (I + J) v||^2 (or prod J) for J with iid N(0, sigma2/d) entries, ||v|| = 1."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(trials):
        v = rng.normal(0, 1, d)
        v /= np.linalg.norm(v)
        for _ in range(L):
            J = rng.normal(0, math.sqrt(sigma2 / d), (d, d))
            v = v + J @ v if residual else J @ v
        vals.append(v @ v)
    return float(np.mean(vals))
