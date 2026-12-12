"""考场版：先放 50 次再取 50 次。失败数 = |B − 50|，B ~ Bin(100, 1/2)。"""
from math import comb, sqrt, pi
N = 50
mad = N * comb(2 * N, N) / 4 ** N            # E|B − N| = N·C(2N, N)/4^N
print("精确：", N - mad)                      # 46.0205
print("近似：", N - sqrt(N / pi))             # 46.0106（E|B − N| ≈ sqrt(N/π)）
