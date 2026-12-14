"""卷积神经网络的基本量：输出尺寸、参数个数、感受野、平移等变、反向传播的公式。只用来核对页面。"""
import numpy as np
from scipy.signal import correlate2d

import conv_exam as E


def out_size(n, k, s=1, p=0):
    return (n + 2 * p - k) // s + 1


def params_conv(cin, cout, k):
    return cout * (cin * k * k + 1)


def params_fc(nin, nout):
    return nout * (nin + 1)


def receptive_field(layers):
    """layers: [(核大小 k, 步长 s), ...]。返回每层输出的一个位置能"看到"输入的多大范围 r，以及相邻输出位置在输入上的间距 j。"""
    r, j, out = 1, 1, []
    for k, s in layers:
        r = r + (k - 1) * j
        j = j * s
        out.append((r, j))
    return out


def check_against_scipy(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(9, 11)); w = rng.normal(size=(3, 3))
    return np.allclose(E.conv2d(x, w), correlate2d(x, w, mode="valid"))


def equivariance(seed=0, shift=(2, 3)):
    """把输入平移，卷积的输出也跟着平移（远离边界的部分完全一致）。"""
    rng = np.random.default_rng(seed)
    x = np.zeros((20, 20)); x[4:9, 5:8] = rng.normal(size=(5, 3))
    w = rng.normal(size=(3, 3))
    y1 = E.conv2d(x, w)
    x2 = np.roll(x, shift, axis=(0, 1))
    y2 = E.conv2d(x2, w)
    return np.allclose(np.roll(y1, shift, axis=(0, 1))[5:15, 5:15], y2[5:15, 5:15])


def conv1d(x, w):
    k = len(w)
    return np.array([x[i:i + k] @ w for i in range(len(x) - k + 1)])


def conv1d_grads(x, w, g):
    """y = conv1d(x, w)，上游梯度 g = ∂L/∂y。∂L/∂w[a] = Σ_i g[i] x[i + a]（g 和 x 做相关）；
    ∂L/∂x[t] = Σ_a g[t − a] w[a]（g 补零后和翻转的 w 做"全"卷积）。"""
    k = len(w)
    gw = np.array([g @ x[a:a + len(g)] for a in range(k)])
    gx = np.convolve(g, w, mode="full")
    return gw, gx


def grad_check(seed=0):
    rng = np.random.default_rng(seed)
    x, w = rng.normal(size=12), rng.normal(size=4)
    g = rng.normal(size=9)
    gw, gx = conv1d_grads(x, w, g)
    eps = 1e-6
    L = lambda xx, ww: conv1d(xx, ww) @ g
    num_w = np.array([(L(x, w + eps * np.eye(4)[a]) - L(x, w - eps * np.eye(4)[a])) / (2 * eps) for a in range(4)])
    num_x = np.array([(L(x + eps * np.eye(12)[t], w) - L(x - eps * np.eye(12)[t], w)) / (2 * eps) for t in range(12)])
    return np.abs(num_w - gw).max(), np.abs(num_x - gx).max()


def demo_image(n=32):
    """一张合成图：一个亮方块和一条斜线。"""
    img = np.zeros((n, n))
    img[6:16, 6:16] = 1.0
    for t in range(n):
        if 0 <= t < n and 18 <= t + 4 < n:
            img[t, min(n - 1, t + 4)] = 1.0
    return img


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
SOBEL_Y = SOBEL_X.T
