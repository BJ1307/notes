// 三个 U[0,3] 的中位数落在 [1,2]：枚举 27 种“低/中/高”组合，再用蒙特卡洛核对。
// 用法：median3 次数     输出 "exact 13/27 0.481..." 和 "mc 估计值"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    long trials = argc > 1 ? std::atol(argv[1]) : 1000000;
    int good = 0;
    for (int c = 0; c < 27; ++c) {                       // c 的三位三进制数：0 低、1 中、2 高
        int a = c % 3, b = c / 3 % 3, d = c / 9, lows = (a == 0) + (b == 0) + (d == 0), highs = (a == 2) + (b == 2) + (d == 2);
        if (lows <= 1 && highs <= 1) ++good;            // 低的不超过一个、高的不超过一个：中位数在中段
    }
    std::printf("exact %d/27 %.6f\n", good, good / 27.0);
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> U(0, 3);
    long hit = 0;
    for (long i = 0; i < trials; ++i) {
        double x[3] = {U(rng), U(rng), U(rng)};
        std::sort(x, x + 3);
        hit += (x[1] >= 1 && x[1] <= 2);
    }
    std::printf("mc %.6f\n", double(hit) / trials);
}
