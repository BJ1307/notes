// 花钱重来：用“门槛 t”的策略模拟无限次重来，扫描几个 t，看哪个最好。
// 用法：redraw lo hi cost 次数      每行 "门槛 平均净收益"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    if (argc < 5) return 1;
    double lo = std::atof(argv[1]), hi = std::atof(argv[2]), cost = std::atof(argv[3]);
    long T = std::atol(argv[4]);
    std::mt19937_64 rng(6);
    std::uniform_real_distribution<double> U(lo, hi);
    double best = hi - std::sqrt(2 * cost * (hi - lo));    // 公式门槛
    for (int k = -2; k <= 2; ++k) {
        double t = best + k * (hi - lo) / 20;
        double sum = 0;
        for (long i = 0; i < T; ++i) {
            double x = U(rng), paid = 0;
            while (x < t) { paid += cost; x = U(rng); }     // 低于门槛就付钱重来
            sum += x - paid;
        }
        std::printf("%.3f %.4f\n", t, sum / T);
    }
}
