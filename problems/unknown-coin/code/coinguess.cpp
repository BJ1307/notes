// 不知道偏差的硬币猜 100 次：用“跟多数”的策略模拟。
// 用法：coinguess trials [p]    不给 p 时每局 p ~ U(0,1)；输出平均收益
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    long trials = argc > 1 ? std::atol(argv[1]) : 1000000;
    double fixedp = argc > 2 ? std::atof(argv[2]) : -1;    // 负数表示 p 随机
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> U(0, 1);
    double tot = 0;
    for (long i = 0; i < trials; ++i) {
        double p = fixedp >= 0 ? fixedp : U(rng);
        int h = 0, t = 0, s = 0;
        for (int k = 0; k < 100; ++k) {
            bool guessH = 2 * h > t || (2 * h == t && U(rng) < 0.5);   // 跟多数，一样多时随便猜
            bool heads = U(rng) < p;
            s += guessH == heads ? 1 : -1;
            h += heads; ++t;
        }
        tot += s;
    }
    std::printf("%.4f\n", tot / trials);
}
