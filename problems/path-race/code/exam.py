"""考场版：一阶估计。均值 μ 的骰子落到某点的概率约 1/μ；重合的点归快的人。"""
N = 1000
for slow, fast in ((6, 10), (4, 6)):
    ms, mf = (slow + 1) / 2, (fast + 1) / 2
    print(f"d{slow} 约 {N / ms - N / (ms * mf):.1f}，d{fast} 约 {N / mf:.1f}")
print("d4 落点数的标准差约", round((N * 1.25 / 2.5 ** 3) ** 0.5, 1))   # 方差 ≈ N σ²/μ³
