// 第 337 题：厚尾噪声下几种斜率估计量的效率。y = b x + t(3) 噪声，比较 OLS、截尾后 OLS、Huber 回归
// 的“平均 ÷ 标准差”（越大越容易认出弱信号）。
// 用法：cs_xsection 每次样本数 重复次数
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 500;
    int trials = argc > 2 ? std::atoi(argv[2]) : 20000;
    const double b = 0.05;
    std::mt19937_64 rng(7);
    std::normal_distribution<double> N01(0, 1);
    std::student_t_distribution<double> T3(3.0);
    double s1[3] = {0, 0, 0}, s2[3] = {0, 0, 0};
    std::vector<double> x(n), y(n), r(n), a(n);
    for (int t = 0; t < trials; ++t) {
        for (int i = 0; i < n; ++i) { x[i] = N01(rng); y[i] = b * x[i] + T3(rng); }
        double sxx = 0, sxy = 0;
        for (int i = 0; i < n; ++i) { sxx += x[i] * x[i]; sxy += x[i] * y[i]; }
        double est[3];
        est[0] = sxy / sxx;                                          // OLS（过原点）
        double med = median(y);
        for (int i = 0; i < n; ++i) a[i] = std::fabs(y[i] - med);
        double mad = median(a) / 0.6745, ym = 0;
        for (int i = 0; i < n; ++i) { r[i] = std::min(std::max(y[i], med - 3 * mad), med + 3 * mad); ym += r[i]; }
        ym /= n;
        double sxw = 0;
        for (int i = 0; i < n; ++i) sxw += x[i] * (r[i] - ym);
        est[1] = sxw / sxx;                                          // y 截尾后 OLS
        double bh = est[0];                                          // Huber：迭代加权最小二乘
        for (int it = 0; it < 30; ++it) {
            for (int i = 0; i < n; ++i) r[i] = y[i] - bh * x[i];
            double mr = median(r);
            for (int i = 0; i < n; ++i) a[i] = std::fabs(r[i] - mr);
            double sc = median(a) / 0.6745, num = 0, den = 0;
            for (int i = 0; i < n; ++i) {
                double u = std::fabs(r[i]) / (1.345 * sc), w = u <= 1 ? 1.0 : 1.0 / u;
                num += w * x[i] * y[i]; den += w * x[i] * x[i];
            }
            bh = num / den;
        }
        est[2] = bh;
        for (int k = 0; k < 3; ++k) { s1[k] += est[k]; s2[k] += est[k] * est[k]; }
    }
    const char* name[3] = {"OLS", "截尾后 OLS", "Huber"};
    for (int k = 0; k < 3; ++k) {
        double m = s1[k] / trials, sd = std::sqrt(s2[k] / trials - m * m);
        std::printf("%-12s 平均 %.4f  标准差 %.4f  平均/标准差 %.3f\n", name[k], m, sd, m / sd);
    }
}
