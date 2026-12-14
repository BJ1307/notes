"""考场版：一只青蛙的最长连跑（动态规划）、三只青蛙两种策略（模拟）、两种先验下“后验 0.9”要多少次成功。"""
import numpy as np

def e_longest(n, p=0.5):                                 # E[最长连续成功] = Σ_L P(最长 > L)
    tot = 0.0
    for L in range(n):
        v = np.zeros(L + 1); v[0] = 1
        for _ in range(n):
            v = np.r_[v.sum() * (1 - p), v[:-1] * p]    # 失败回 0，成功 +1，超过 L 的丢掉
        if 1 - v.sum() < 1e-12: break
        tot += 1 - v.sum()
    return tot

print("一只青蛙 100 跳：", round(e_longest(100), 3), "  平均分三份：", round(2 * e_longest(33) + e_longest(34), 3))

rng = np.random.default_rng(0); T = 20000
s = np.zeros((T, 3), int); m = np.zeros((T, 3), int); r = np.arange(T)
for t in range(100):                                      # 跳“离刷新纪录最近”的那只
    i = ((m - s) * 1000 + m).argmin(1); w = rng.random(T) < 0.5
    s[r, i] = np.where(w, s[r, i] + 1, 0); m[r, i] = np.maximum(m[r, i], s[r, i])
print("三只、纪录之和、离纪录最近优先：", round(m.sum(1).mean(), 2))

g = np.linspace(0, 1, 20001); prior_n = np.exp(-0.5 * ((g - 0.5) / 0.2) ** 2)
for name, prior in (("均匀", np.ones_like(g)), ("正态", prior_n)):
    k = next(k for k in range(200) if (prior * g ** k * g).sum() / (prior * g ** k).sum() >= 0.9)
    w = prior * g ** k; w /= w.sum(); mu = (w * g).sum()
    print(f"{name}先验：连续 {k} 次成功后验均值到 0.9，后验标准差 {np.sqrt((w * (g - mu) ** 2).sum()):.3f}，"
          f"新青蛙 p > 0.9 的概率 {prior[g > 0.9].sum() / prior.sum():.3f}")
