// 1–5 卡组牌堆：枚举牌堆（总张数 n），求对手最小期望付出的最大值；再模拟 1:2:3:4:5 牌堆。
// 用法：deck n trials    输出：best 值 和 张数；对手 claim 每个数时的模拟平均付出
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 15;
    long trials = argc > 2 ? std::atol(argv[2]) : 400000;
    double best = -1; int bc[6] = {0};
    for (int a = 0; a <= n; ++a) for (int b = 0; a + b <= n; ++b) for (int c = 0; a + b + c <= n; ++c)
        for (int d = 0; a + b + c + d <= n; ++d) {
            int cnt[6] = {0, a, b, c, d, n - a - b - c - d};
            double v = 1e18;                                      // 对手挑付得最少的数
            for (int k = 1; k <= 5; ++k) if (cnt[k] > 0) { double cost = double(k) * n / cnt[k]; if (cost < v) v = cost; }
            if (v > best + 1e-12) { best = v; for (int k = 1; k <= 5; ++k) bc[k] = cnt[k]; }
        }
    std::printf("best %.6f %d %d %d %d %d\n", best, bc[1], bc[2], bc[3], bc[4], bc[5]);
    std::mt19937_64 rng(7);
    std::uniform_int_distribution<int> draw(0, 14);              // 1:2:3:4:5 的 15 张牌
    int deck[15], idx = 0;
    for (int k = 1; k <= 5; ++k) for (int j = 0; j < k; ++j) deck[idx++] = k;
    for (int k = 1; k <= 5; ++k) {
        double tot = 0;
        for (long t = 0; t < trials; ++t) {
            for (;;) { tot += k; if (deck[draw(rng)] == k) break; }  // 每轮付 k，抽中就结束
        }
        std::printf("claim %d %.4f\n", k, tot / trials);
    }
}
