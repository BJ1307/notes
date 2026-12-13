import math

import numpy as np

INVPHI = (math.sqrt(5) - 1) / 2


def golden(f, a, b, tol=1e-8):
    c, d = b - INVPHI * (b - a), a + INVPHI * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - INVPHI * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + INVPHI * (b - a)
            fd = f(d)
    return (a + b) / 2


def newton(df, d2f, x, tol=1e-12, max_iter=50):
    for _ in range(max_iter):
        step = df(x) / d2f(x)
        x -= step
        if abs(step) < tol:
            break
    return x


def gradient_descent(f, grad, x, tol=1e-8, max_iter=100_000):
    t = 1.0
    for _ in range(max_iter):
        g = grad(x)
        if g @ g < tol ** 2:
            break
        while f(x - t * g) > f(x) - 0.5 * t * (g @ g):
            t /= 2
        x = x - t * g
        t *= 2
    return x
