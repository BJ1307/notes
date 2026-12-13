// 先到 4 次：模拟比赛长度和“第 1 次正面、第 6 次结束时谁赢”。
// 用法：firstfour p trials    输出：P(长度 = 7)  P(你赢 | 第 1 次正面且第 6 次结束)
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    double p = argc > 1 ? std::atof(argv[1]) : 0.5;
    long trials = argc > 2 ? std::atol(argv[2]) : 2000000;
    std::mt19937_64 rng(9);
    std::bernoulli_distribution heads(p);
    long len7 = 0, cond = 0, condWin = 0;
    for (long i = 0; i < trials; ++i) {
        int h = 0, t = 0, n = 0;
        bool firstH = false;
        while (h < 4 && t < 4) {
            bool x = heads(rng);
            if (n == 0) firstH = x;               // 记下第 1 次
            h += x; t += !x; ++n;
        }
        if (n == 7) ++len7;
        if (firstH && n == 6) { ++cond; if (h == 4) ++condWin; }
    }
    std::printf("%.5f %.5f\n", double(len7) / trials, double(condWin) / cond);
}
