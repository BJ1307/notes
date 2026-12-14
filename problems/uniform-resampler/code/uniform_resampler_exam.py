import random


class UniformResampler:
    def __init__(self, lo, hi, k):
        self.lo, self.k = lo, k
        self.w = (hi - lo) / k
        self.cnt = [0] * k

    def offer(self, x):
        j = min(int((x - self.lo) / self.w), self.k - 1)
        self.cnt[j] += 1
        return random.random() < min(self.cnt) / self.cnt[j]


if __name__ == "__main__":
    random.seed(0)
    rs = UniformResampler(0.0, 1.0, 20)
    n, kept = 200_000, []
    for _ in range(n):
        x = (-1 + (1 + 15 * random.random()) ** 0.5) / 3
        if rs.offer(x):
            kept.append(x)
    print(f"accept {len(kept) / n:.3f}")
    print(" ".join(f"{sum(i / 10 <= v < (i + 1) / 10 for v in kept) / len(kept):.3f}" for i in range(10)))
