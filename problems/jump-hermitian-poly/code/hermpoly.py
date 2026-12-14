"""第 354 题：Hermitian 矩阵 A 满足 A^5 + A^3 + A = I，A 是不是 I。"""
import numpy as np

COEF = [1, 0, 1, 0, 1, -1]          # p(x) = x^5 + x^3 + x - 1


def f(x):
    return x ** 5 + x ** 3 + x


def real_root(tol=1e-15):
    """p 严格递增，在 [0, 1] 上二分。"""
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 1 else (lo, mid)
    return (lo + hi) / 2


def all_roots():
    return np.roots(COEF)


def matpoly(A):
    A2 = A @ A
    return A2 @ A2 @ A + A2 @ A + A


def random_hermitian(n, rng):
    M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (M + M.conj().T) / 2


def spectral_map_check(n=6, seed=0):
    """随机 Hermitian 矩阵 H：f(H) 的特征值等于 f(H 的特征值)。返回最大误差。"""
    rng = np.random.default_rng(seed)
    H = random_hermitian(n, rng)
    ev = np.linalg.eigvalsh(H)
    return float(np.max(np.abs(np.sort(np.linalg.eigvalsh(matpoly(H))) - np.sort(f(ev)))))


def solve_hermitian_by_iteration(n=4, seed=1, iters=200):
    """从随机 Hermitian 矩阵出发，对每个特征值做牛顿迭代解 f(λ) = 1，再拼回矩阵；
    结果总是 λ0 I（与起点无关）。返回与 λ0 I 的距离、残差。"""
    rng = np.random.default_rng(seed)
    H = random_hermitian(n, rng)
    ev, U = np.linalg.eigh(H)
    for _ in range(iters):
        ev = ev - (f(ev) - 1) / (5 * ev ** 4 + 3 * ev ** 2 + 1)
    A = U @ np.diag(ev) @ U.conj().T
    l0 = real_root()
    return float(np.max(np.abs(A - l0 * np.eye(n)))), float(np.max(np.abs(matpoly(A) - np.eye(n))))


def companion():
    """p 的友矩阵：实矩阵、不对称，满足 p(C) = 0，也就是 C^5 + C^3 + C = I。"""
    C = np.zeros((5, 5))
    C[1:, :-1] = np.eye(4)
    C[:, -1] = -np.array(COEF[::-1][:-1], float)   # 最后一列是 -(a0, a1, a2, a3, a4)
    return C


def non_hermitian_examples():
    C = companion()
    r = all_roots()
    D = np.diag(r)
    return dict(
        companion_residual=float(np.max(np.abs(matpoly(C) - np.eye(5)))),
        companion_is_symmetric=bool(np.allclose(C, C.T)),
        companion_eigs=np.sort_complex(np.linalg.eigvals(C)),
        diag_residual=float(np.max(np.abs(matpoly(D) - np.eye(5)))),
    )


def min_gap_between_roots():
    r = all_roots()
    return float(min(abs(a - b) for i, a in enumerate(r) for b in r[i + 1:]))
