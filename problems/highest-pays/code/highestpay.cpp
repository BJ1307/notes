// 报数最高者付钱（只有一个随机对手 U[0,100]）：扫描 x，模拟期望收益，最大值应在 100/3 附近。
// 用法：highestpay 次数     每行 "x 模拟期望 公式"
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    long T = argc > 1 ? std::atol(argv[1]) : 1000000;
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> U(0, 100);
    for (int x = 10; x <= 60; x += 5) {
        double s = 0;
        for (long i = 0; i < T; ++i) {
            double y = U(rng);
            s += x > y ? -y : x;                        // 我最高就付对手的数，否则对手付我 x
        }
        std::printf("%d %.4f %.4f\n", x, s / T, x - 1.5 * x * x / 100.0);
    }
}
