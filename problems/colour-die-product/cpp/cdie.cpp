// 三色骰子掷 n 次（默认 21）：精确算 abc 的分布、均值、标准差，以及看到一部分结果后的条件期望。
// 用法：./cdie [n] [a0 b0 c0]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

// log(n!)，用来算多项分布系数，避免整数溢出
static double lfact(int n) { return std::lgamma(n + 1.0); }

// 掷 r 次、三色等概率时 (a, b, c) 的概率
static double pmf(int a, int b, int c) {
    int r = a + b + c;
    return std::exp(lfact(r) - lfact(a) - lfact(b) - lfact(c) - r * std::log(3.0));
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 21;
    int a0 = argc > 4 ? std::atoi(argv[2]) : 0, b0 = argc > 4 ? std::atoi(argv[3]) : 0, c0 = argc > 4 ? std::atoi(argv[4]) : 0;
    int r = n - a0 - b0 - c0;                       // 还剩几次

    std::map<long, double> dist;                     // 最终乘积 -> 概率
    for (int a = 0; a <= r; ++a)
        for (int b = 0; a + b <= r; ++b) {
            int c = r - a - b;
            long v = (long)(a0 + a) * (b0 + b) * (c0 + c);
            dist[v] += pmf(a, b, c);
        }

    double m1 = 0, m2 = 0, best = -1;
    long mode = 0;
    for (auto& [v, p] : dist) {
        m1 += v * p;
        m2 += (double)v * v * p;
        if (p > best) { best = p; mode = v; }
    }
    // 第 5.4 节的公式：E = a0 b0 c0 + (r/3) Σ a0 b0 + (r(r-1)/9) Σ a0 + r(r-1)(r-2)/27
    double formula = (double)a0 * b0 * c0 + r / 3.0 * (a0 * b0 + b0 * c0 + c0 * a0)
                   + r * (r - 1) / 9.0 * (a0 + b0 + c0) + r * (r - 1.0) * (r - 2) / 27.0;

    double acc = 0;
    long median = 0;
    for (auto& [v, p] : dist) { acc += p; if (acc >= 0.5) { median = v; break; } }

    std::printf("mean %.6f\nformula %.6f\nsd %.6f\nmedian %ld\nmode %ld\npmode %.6f\nvalues %zu\n",
                m1, formula, std::sqrt(m2 - m1 * m1), median, mode, best, dist.size());
    return 0;
}
