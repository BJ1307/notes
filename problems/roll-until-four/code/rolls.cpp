// 一直掷骰子直到出现 t：所有点数里最大值的期望（公式 + 模拟）。
// 用法：rolls n t trials    输出：公式值 模拟值
#include <cstdio>
#include <cstdlib>
#include <random>
#include <algorithm>

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 6;
    int t = argc > 2 ? std::atoi(argv[2]) : 4;
    long trials = argc > 3 ? std::atol(argv[3]) : 1000000;
    double formula = t;                                  // E[M] = t + Σ_{m=t}^{n−1} (1 − 1/(n − m + 1))
    for (int m = t; m < n; ++m) formula += 1.0 - 1.0 / (n - m + 1);
    std::mt19937_64 rng(11);
    std::uniform_int_distribution<int> die(1, n);
    double tot = 0;
    for (long i = 0; i < trials; ++i) {
        int m = 0, r;
        do { r = die(rng); m = std::max(m, r); } while (r != t);
        tot += m;
    }
    std::printf("%.6f %.6f\n", formula, tot / trials);
}
