// 二手车：对每个价格 P，模拟“卖家 X ≤ P 才卖”，统计成交时买家的平均价值 1.5X，看买家愿不愿意买。
// 用法：lemons lo hi 次数      每行 "P 卖家愿意的比例 买家眼里的价值"
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    double lo = std::atof(argv[1]), hi = std::atof(argv[2]);
    long T = std::atol(argv[3]);
    std::mt19937_64 rng(8);
    std::uniform_real_distribution<double> U(lo, hi);
    for (int P = 10; P <= 60; P += 10) {
        long sell = 0; double val = 0;
        for (long i = 0; i < T; ++i) {
            double x = U(rng);
            if (x <= P) { ++sell; val += 1.5 * x; }          // 卖家愿意卖：买家拿到的车值 1.5x
        }
        std::printf("%d %.4f %.4f\n", P, double(sell) / T, sell ? val / sell : 0.0);
    }
}
