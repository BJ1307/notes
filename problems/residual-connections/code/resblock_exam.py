import numpy as np


def forward(h0, Ws, residual=True):
    hs = [h0]
    for W in Ws:
        z = np.maximum(hs[-1], 0) @ W
        hs.append(hs[-1] + z if residual else z)
    return hs


def backward(hs, Ws, g_top, residual=True):
    g, grads = g_top, [None] * len(Ws)
    for l in range(len(Ws) - 1, -1, -1):
        grads[l] = np.maximum(hs[l], 0).T @ g
        back = (g @ Ws[l].T) * (hs[l] > 0)
        g = g + back if residual else back
    return g, grads
