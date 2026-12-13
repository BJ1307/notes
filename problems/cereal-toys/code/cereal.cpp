// 麦片盒玩具：m 种玩具、买 n 盒，不同玩具数的期望（公式 + 模拟核对）。
// 用法：toys m n trials    输出：公式 模拟
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    int m = argc > 1 ? std::atoi(argv[1]) : 5;
    int n = argc > 2 ? std::atoi(argv[2]) : 7;
    long trials = argc > 3 ? std::atol(argv[3]) : 1000000;
    double formula = m * (1 - std::pow(1 - 1.0 / m, n));   // 每种玩具出现的概率 1 − (1 − 1/m)^n，乘 m
    std::mt19937_64 rng(5);
    std::uniform_int_distribution<int> toy(0, m - 1);
    double tot = 0;
    std::vector<char> seen(m);
    for (long t = 0; t < trials; ++t) {
        std::fill(seen.begin(), seen.end(), 0);
        int d = 0;
        for (int i = 0; i < n; ++i) {
            int x = toy(rng);
            if (!seen[x]) { seen[x] = 1; ++d; }           // 第一次见到这种玩具
        }
        tot += d;
    }
    std::printf("%.6f %.6f\n", formula, tot / trials);
}
