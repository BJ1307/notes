"""第 355 题：(X1, X2) 联合正态，均值 0，方差 1，协方差 0.5 的两个条件期望。"""
import numpy as np

RHO = 0.5
SIGMA = np.array([[1.0, RHO], [RHO, 1.0]])


def cond_given_x1(x1, rho=RHO):
    """X2 | X1 = x1 的均值和方差。"""
    return rho * x1, 1 - rho ** 2


def cond_given_sum(s, rho=RHO):
    """X2 | X1 + X2 = s 的均值和方差（由 (X2, S) 的协方差算）。"""
    cov = rho + 1.0
    var_s = 2 + 2 * rho
    return cov / var_s * s, 1 - cov ** 2 / var_s


def schur(Sigma, a, b, value):
    """一般公式：已知线性组合 b·X = value 时，a·X 的条件均值和方差。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    cab = a @ Sigma @ b
    vb = b @ Sigma @ b
    return cab / vb * value, a @ Sigma @ a - cab ** 2 / vb


def sample(n, seed=0, rho=RHO):
    rng = np.random.default_rng(seed)
    z1, z2 = rng.normal(size=(2, n))
    x1 = z1
    x2 = rho * z1 + np.sqrt(1 - rho ** 2) * z2
    return x1, x2


def mc_conditionals(n=4_000_000, h=0.01, seed=0):
    x1, x2 = sample(n, seed)
    w1 = np.abs(x1 - 1) < h
    w2 = np.abs(x1 + x2 - 1) < h
    return dict(n1=int(w1.sum()), m1=float(x2[w1].mean()), v1=float(x2[w1].var()),
                n2=int(w2.sum()), m2=float(x2[w2].mean()), v2=float(x2[w2].var()),
                cov=float(np.cov(x1, x2)[0, 1]), var1=float(x1.var()), var2=float(x2.var()))
