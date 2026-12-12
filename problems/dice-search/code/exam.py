"""考场版：先算每个骰子状态 (L, k) 的指数（只玩这一个骰子时“每中一次的最小平均花费”），
每次掷指数最小的骰子；再模拟真实游戏（面数是 d10..d100 的随机排列）看平均花多少。"""
import numpy as np

K = 120                                                     # 掷过的次数上限
L_ = np.arange(11)


def post(L, k):                                              # 只看自己时的后验：∝ v^(−k)，v ≥ max(L, 1)
    v = np.arange(1, 11); lo = max(L, 1)
    w = np.where(v >= lo, (lo / v) ** k, 0.0)
    return w / w.sum()


p60 = np.zeros((11, K + 1)); pc = np.zeros((11, K + 1, 11))
for L in range(11):
    for k in range(K + 1):
        q = post(L, k)
        for v in range(1, 11):
            if v >= 6:
                p60[L, k] += q[v - 1] / (10 * v)
            for c in range(1, v + 1):
                pc[L, k, c] += q[v - 1] * (9 if c == 6 else 10) / (10 * v)

R = np.arange(55, 300, 0.1)[:, None]                         # 扫一遍奖金
W = np.where(L_ >= 6, np.maximum(0, R - 10 * L_), 0.0)       # 掷很多次以后：面数已知
idx = np.full((11, K + 1), np.inf)
nxt = np.maximum.outer(L_, L_)
for k in range(K, -1, -1):
    W = np.maximum(0, -1 + p60[:, k] * R + np.einsum("lc,rlc->rl", pc[:, k], W[:, nxt]))
    ok = W > 1e-9
    idx[:, k] = np.where(ok.any(0), R[np.argmax(ok, 0), 0], np.inf)


def play(rng):
    n = 10 * (rng.permutation(10) + 1)                       # 真实面数
    L = np.zeros(10, int); k = np.zeros(10, int); cost = 0
    while True:
        j = int(np.argmin(idx[L, np.minimum(k, K)]))         # 指数最小的骰子
        r = rng.integers(1, n[j] + 1); cost += 1
        if r == 60:
            return cost
        L[j] = max(L[j], (r + 9) // 10); k[j] += 1


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    c = np.array([play(rng) for _ in range(5000)])
    print(f"新骰子的指数 {idx[0, 0]:.1f}；平均花费 {c.mean():.1f} ± {c.std() / np.sqrt(len(c)):.1f}，游戏价值约 {100 - c.mean():.1f}")
