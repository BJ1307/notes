"""凸函数最小化：一维的黄金分割、抛物线插值、导数二分、割线、牛顿；多维的梯度下降、Nesterov、牛顿、BFGS；不可导点。"""
import math

import numpy as np

INVPHI = (math.sqrt(5) - 1) / 2

# ---------- 一维测试函数：e^x + e^{-2x}，最小点 ln2 / 3 ----------
F1 = lambda x: math.exp(x) + math.exp(-2 * x)
DF1 = lambda x: math.exp(x) - 2 * math.exp(-2 * x)
D2F1 = lambda x: math.exp(x) + 4 * math.exp(-2 * x)
X1 = math.log(2) / 3


class Counter:
    """包一层，记录调用次数和每次调用时的位置。"""

    def __init__(self, f):
        self.f, self.n, self.xs = f, 0, []

    def __call__(self, x):
        self.n += 1
        self.xs.append(x)
        return self.f(x)


def golden_trace(f, a, b, n_eval=60):
    """返回每次求值后的区间中点（当前最好的估计），用来画误差随求值次数的曲线。"""
    out = []
    c, d = b - INVPHI * (b - a), a + INVPHI * (b - a)
    fc, fd = f(c), f(d)
    out += [(a + b) / 2, (a + b) / 2]
    intervals = [(a, b, c, d)]
    while len(out) < n_eval:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - INVPHI * (b - a); fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + INVPHI * (b - a); fd = f(d)
        out.append((a + b) / 2)
        intervals.append((a, b, c, d))
    return out, intervals


def bisect_deriv_trace(df, a, b, n_eval=60):
    out = []
    for _ in range(n_eval):
        m = (a + b) / 2
        if df(m) > 0:
            b = m
        else:
            a = m
        out.append((a + b) / 2)
    return out


def parabolic_trace(f, a, b, n_eval=40, tol=1e-10):
    """带括号的逐次抛物线插值（简化的 Brent）：保持 a < x < b 且 f(x) 最小；
    过这三点画抛物线、跳到顶点；顶点不在括号里或离 x 太近时，改走黄金分割的一步。"""
    x = a + (1 - INVPHI) * (b - a)
    fa, fx, fb = f(a), f(x), f(b)
    out = [x, x, x]
    while len(out) < n_eval and b - a > tol:
        num = (x - a) ** 2 * (fx - fb) - (x - b) ** 2 * (fx - fa)
        den = (x - a) * (fx - fb) - (x - b) * (fx - fa)
        u = x - 0.5 * num / den if den != 0 else None
        if u is None or not (a < u < b) or abs(u - x) < 1e-12 * max(1.0, abs(x)):
            u = x + (1 - INVPHI) * ((b - x) if (b - x) > (x - a) else (a - x))
        fu = f(u)
        if fu < fx:
            if u < x:
                b, fb = x, fx
            else:
                a, fa = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a, fa = u, fu
            else:
                b, fb = u, fu
        out.append(x)
    return out


def secant_trace(df, x0, x1, n_eval=30):
    out = [x0, x1]
    g0, g1 = df(x0), df(x1)
    while len(out) < n_eval and g1 != g0:
        x0, x1 = x1, x1 - g1 * (x1 - x0) / (g1 - g0)
        g0, g1 = g1, df(x1)
        out.append(x1)
    return out


def newton_trace(df, d2f, x, n_iter=12):
    out = [x]
    for _ in range(n_iter):
        h = d2f(x)
        if h == 0:
            break
        x = x - df(x) / h
        out.append(x)
    return out


# ---------- 多维：Boyd–Vandenberghe 的例子 f(x) = log(e^{x1+3x2-0.1} + e^{x1-3x2-0.1} + e^{-x1-0.1}) ----------

def f2(x):
    a = np.array([x[0] + 3 * x[1] - 0.1, x[0] - 3 * x[1] - 0.1, -x[0] - 0.1])
    m = a.max()
    return m + math.log(np.exp(a - m).sum())


def g2(x):
    a = np.array([x[0] + 3 * x[1] - 0.1, x[0] - 3 * x[1] - 0.1, -x[0] - 0.1])
    w = np.exp(a - a.max()); w /= w.sum()
    A = np.array([[1, 3], [1, -3], [-1, 0]], float)
    return A.T @ w


def h2(x):
    a = np.array([x[0] + 3 * x[1] - 0.1, x[0] - 3 * x[1] - 0.1, -x[0] - 0.1])
    w = np.exp(a - a.max()); w /= w.sum()
    A = np.array([[1, 3], [1, -3], [-1, 0]], float)
    return A.T @ (np.diag(w) - np.outer(w, w)) @ A


X2 = np.array([-0.5 * math.log(2), 0.0])          # 最优点（可以从对称性和一阶条件解出）
F2STAR = f2(X2)


def gd_fixed(grad, x, t, n):
    xs = [x.copy()]
    for _ in range(n):
        x = x - t * grad(x); xs.append(x.copy())
    return xs


def gd_backtrack(f, grad, x, n, alpha=0.3, beta=0.5):
    xs, nf = [x.copy()], [0]
    cnt = 0
    for _ in range(n):
        g = grad(x); t = 1.0; fx = f(x); cnt += 1
        while f(x - t * g) > fx - alpha * t * (g @ g):
            t *= beta; cnt += 1
        cnt += 1
        x = x - t * g; xs.append(x.copy()); nf.append(cnt)
    return xs, nf


def nesterov(grad, x, t, n):
    xs, y, xp = [x.copy()], x.copy(), x.copy()
    for k in range(1, n + 1):
        xn = y - t * grad(y)
        y = xn + (k - 1) / (k + 2) * (xn - xp)
        xp = xn; xs.append(xn.copy())
    return xs


def newton_nd(f, grad, hess, x, n, alpha=0.3, beta=0.5):
    xs = [x.copy()]
    for _ in range(n):
        g, H = grad(x), hess(x)
        d = -np.linalg.solve(H, g)
        t = 1.0
        while f(x + t * d) > f(x) + alpha * t * (g @ d):
            t *= beta
        x = x + t * d; xs.append(x.copy())
    return xs


def bfgs(f, grad, x, n, alpha=0.3, beta=0.5):
    xs = [x.copy()]
    Hinv = np.eye(len(x)); g = grad(x)
    for _ in range(n):
        d = -Hinv @ g
        t = 1.0
        while f(x + t * d) > f(x) + alpha * t * (g @ d):
            t *= beta
        s = t * d; xn = x + s; gn = grad(xn); yv = gn - g
        if s @ yv > 1e-16:
            rho = 1 / (s @ yv); I = np.eye(len(x))
            Hinv = (I - rho * np.outer(s, yv)) @ Hinv @ (I - rho * np.outer(yv, s)) + rho * np.outer(s, s)
        x, g = xn, gn; xs.append(x.copy())
        if g @ g < 1e-30:
            break
    return xs


def quad_kappa(kappa):
    """二维二次函数 (x1² + κ x2²)/2：条件数 κ，L = κ，μ = 1。"""
    f = lambda x: 0.5 * (x[0] ** 2 + kappa * x[1] ** 2)
    g = lambda x: np.array([x[0], kappa * x[1]])
    return f, g


# ---------- 不可导：f(x) = |x − 0.3| + x²/2，最小点正好在折点 0.3 ----------
FK = lambda x: abs(x - 0.3) + 0.5 * x * x
XK = 0.3


def subgrad_K(x):
    return (1.0 if x > 0.3 else (-1.0 if x < 0.3 else 0.0)) + x


def subgradient_trace(x, n, step=lambda k: 1 / math.sqrt(k + 1)):
    xs, best = [x], [FK(x)]
    for k in range(n):
        x = x - step(k) * subgrad_K(x)
        xs.append(x); best.append(min(best[-1], FK(x)))
    return xs, best


def newton_on_kink(x, n):
    """把 |x − 0.3| 当成光滑的（二阶导数只剩 1）：牛顿步在 ±1 附近来回跳。"""
    xs = [x]
    for _ in range(n):
        x = x - subgrad_K(x) / 1.0
        xs.append(x)
    return xs


def prox_grad_trace(x, n, t=1.0):
    """f = g + h，g = x²/2（光滑），h = |x − 0.3|（近端算子是以 0.3 为中心的软阈值）。"""
    xs = [x]
    for _ in range(n):
        v = x - t * x
        x = 0.3 + math.copysign(max(abs(v - 0.3) - t, 0.0), v - 0.3)
        xs.append(x)
    return xs


def smoothed_newton(x, deltas=(1e-1, 1e-2, 1e-3, 1e-4, 1e-6), iters=12):
    """把 |u| 换成 √(u² + δ²)，带回溯线搜索的牛顿法求解，δ 逐步变小，每次从上一个解开始（延续法）。"""
    xs = [x]
    for dl in deltas:
        F = lambda z: math.sqrt((z - 0.3) ** 2 + dl * dl) + 0.5 * z * z
        for _ in range(iters):
            u = x - 0.3
            g = u / math.sqrt(u * u + dl * dl) + x
            h = dl * dl / (u * u + dl * dl) ** 1.5 + 1
            d = -g / h
            step = 1.0
            while F(x + step * d) > F(x) + 0.3 * step * g * d:
                step /= 2
            x = x + step * d
            xs.append(x)
    return xs
