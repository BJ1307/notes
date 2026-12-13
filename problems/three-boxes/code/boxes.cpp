// 三个盒子扔球：落进空盒 +1、落进有球的盒子 −1。
// 用法：boxes n trials    输出：扔 2 个球的期望、球不限时的最优期望（动态规划）、按最优策略模拟的平均
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 3;
    long trials = argc > 2 ? std::atol(argv[2]) : 1000000;
    double two = 1.0 + double(n - 2) / n;               // 第一个球 +1，第二个球 (n−1)/n − 1/n
    std::vector<double> W(n + 1, 0.0);                  // W[j]：有 j 个盒子有球时的最优期望
    for (int j = n - 1; j >= 0; --j) {
        double cont = (double(n - 2 * j) + (n - j) * W[j + 1]) / (n - j);
        W[j] = std::max(0.0, cont);
    }
    std::mt19937_64 rng(7);
    std::uniform_int_distribution<int> box(0, n - 1);
    double tot = 0;
    for (long t = 0; t < trials; ++t) {
        std::vector<char> full(n, 0);
        int j = 0, s = 0;
        while (2 * j < n) {                             // 有球的盒子不到一半就继续
            int b = box(rng);
            if (full[b]) --s; else { ++s; full[b] = 1; ++j; }
        }
        tot += s;
    }
    std::printf("%.6f %.6f %.6f\n", two, W[0], tot / trials);
}
