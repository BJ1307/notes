// 成对抵消的收集：h_k = (n + k h_{k-1}) / (n - k)，T_n = Σ h_k，只用两个变量（常数额外空间）；再模拟 n = 3。
// 用法：./toys NMAX GAMES SEED   输出：每行 "n T_n T_n/2^n"，最后一行是 n = 3 的模拟平均。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

long double expected_time(int n) {
    long double h = 0, tot = 0;
    for (int k = 0; k < n; ++k) {
        h = (n + k * h) / (n - k);
        tot += h;
    }
    return tot;
}

int main(int argc, char** argv) {
    int nmax = argc > 1 ? std::atoi(argv[1]) : 30;
    long long games = argc > 2 ? std::atoll(argv[2]) : 1000000;
    std::mt19937_64 rng(argc > 3 ? std::atoll(argv[3]) : 1);
    for (int n = 1; n <= nmax; ++n) {
        long double t = expected_time(n);
        std::printf("%d %.6Lf %.6Lf\n", n, t, t / std::pow(2.0L, n));
    }
    long long total = 0;
    for (long long g = 0; g < games; ++g) {
        int mask = 0, t = 0;              // 第 i 位 = 第 i 种的奇偶
        while (mask != 7) { mask ^= 1 << (rng() % 3); ++t; }
        total += t;
    }
    std::printf("%.6f\n", total / (double)games);
    return 0;
}
