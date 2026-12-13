// 绿皮书的两道掷骰子题：版本一模拟，版本二倒推。
// 用法：gbdice n trials    输出：版本一的模拟平均；版本二 E_1..E_n
#include <cstdio>
#include <cstdlib>
#include <random>
#include <algorithm>

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 6;
    long trials = argc > 2 ? std::atol(argv[2]) : 2000000;
    std::mt19937_64 rng(3);
    std::uniform_int_distribution<int> die(1, 6);
    double tot = 0;
    for (long t = 0; t < trials; ++t) {            // 版本一：每次拿点数，4–6 继续
        int x;
        do { x = die(rng); tot += x; } while (x >= 4);
    }
    std::printf("continue %.4f\n", tot / trials);
    double E = 3.5;                                 // 版本二：E_1 = 3.5
    std::printf("upto 1 %.6f\n", E);
    for (int k = 2; k <= n; ++k) {
        double s = 0;
        for (int v = 1; v <= 6; ++v) s += std::max(double(v), E);   // 比 E 大就留下
        E = s / 6;
        std::printf("upto %d %.6f\n", k, E);
    }
}
