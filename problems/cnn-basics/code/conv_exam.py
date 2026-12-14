import numpy as np


def conv2d(x, w, stride=1, pad=0):
    x = np.pad(x, pad)
    k = w.shape[0]
    h = (x.shape[0] - k) // stride + 1
    v = (x.shape[1] - k) // stride + 1
    out = np.empty((h, v))
    for i in range(h):
        for j in range(v):
            patch = x[i * stride:i * stride + k, j * stride:j * stride + k]
            out[i, j] = np.sum(patch * w)
    return out


def maxpool(x, k=2):
    h, v = x.shape[0] // k, x.shape[1] // k
    return x[:h * k, :v * k].reshape(h, k, v, k).max(axis=(1, 3))
