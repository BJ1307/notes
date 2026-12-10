// 第 44 题：夏普、收益相同的 HFT（每天 2000 笔）和 MFT（每天 200 笔）。和 hft.py 同一套计算、同一串随机数。
// 输入一行模式：
//   pertrade   单笔交易的均值、标准差、单笔夏普；每笔多付成本以后的夏普
//   capacity   平方根冲击下，规模放大 k 倍的日收益（以现在为 1）和最优规模
//   combine    两个策略组合后的夏普
//   autocorr   日收益有自相关时，"日夏普 × √252"高估了多少（模拟 + Lo 公式）
//   tail       夏普相同、一个有跳跃风险：偏度、最差一天、1% 分位、最大回撤
#include <algorithm>  // std::sort, std::max, std::min
#include <cmath>      // std::sqrt, std::log, std::cos, std::pow, std::floor
#include <cstdint>    // std::uint64_t
#include <cstdio>     // std::printf
#include <iostream>   // std::cin
#include <string>
#include <vector>

const double PI = std::acos(-1.0);

struct SplitMix64 {                                           // 和 Python 版逐位相同的随机数
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }            // [0, 1)
    double normal() {
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53;           // (0, 1]
        const double u2 = static_cast<double>(next() >> 11) * 0x1.0p-53;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

double mean(const std::vector<double>& x) { double s = 0; for (double v : x) s += v; return s / x.size(); }
double sd(const std::vector<double>& x) {
    const double m = mean(x); double s = 0;
    for (double v : x) s += (v - m) * (v - m);
    return std::sqrt(s / (x.size() - 1));
}

// Lo (2002)：AR(1) 日收益的正确年化系数 / √q
double lo_factor(double phi, int q = 252) {
    double s = 0;
    for (int k = 1; k < q; ++k) s += (q - k) * std::pow(phi, k);
    return q / std::sqrt(q + 2 * s) / std::sqrt(static_cast<double>(q));
}

int main() {
    std::string mode;
    std::cin >> mode;
    const double R = 1.0, D = std::sqrt(252.0) / 2.0;         // 日均收益 1，日波动 D：年化夏普 2
    const int NH = 2000, NM = 200;
    if (mode == "pertrade") {
        for (int N : {NH, NM}) {
            const double mu = R / N, s = D / std::sqrt(static_cast<double>(N));
            std::printf("N %d mu %.6f s %.6f trade_sharpe %.6f\n", N, mu, s, mu / s);
        }
        // 每笔多付 delta（以 R 为单位）：夏普 = 2·(1 − N·delta/R)
        for (double delta : {0.0, 0.0001, 0.00025, 0.0005, 0.001})
            std::printf("delta %.5f hft %+.3f mft %+.3f\n", delta, 2 * (1 - NH * delta / R), 2 * (1 - NM * delta / R));
    } else if (mode == "capacity") {
        const double c = 1e-4;                                 // 现在每笔付的冲击（以 R 为单位）
        for (int N : {NH, NM}) {
            const double e = R / N + c;                        // 毛边际
            const double k_star = std::pow(2 * e / (3 * c), 2), k0 = std::pow(e / c, 2);
            const double best = N * (e * k_star - c * std::pow(k_star, 1.5)) / R;
            std::printf("N %d k_star %.2f best %.4f k_zero %.2f\n", N, k_star, best, k0);
            for (double k : {1.0, 4.0, 16.0, 36.0, 100.0, 1000.0})
                std::printf("  k %g net %.4f\n", k, N * (e * k - c * std::pow(k, 1.5)) / R);
        }
    } else if (mode == "combine") {
        for (double rho : {-0.3, 0.0, 0.2, 0.5, 0.9}) {
            const double s1 = 2, s2 = 2;
            std::printf("rho %+.1f combined %.4f\n", rho, std::sqrt((s1 * s1 + s2 * s2 - 2 * rho * s1 * s2) / (1 - rho * rho)));
        }
    } else if (mode == "autocorr") {
        const int years = 100, days = 252 * years, trials = 100;
        const double sr_daily = 2.0 / std::sqrt(252.0);
        for (double phi : {0.0, 0.1, 0.2, 0.3}) {
            const double a = std::sqrt(1 - phi * phi);
            double naive = 0, truth = 0;
            for (int k = 0; k < trials; ++k) {
                SplitMix64 rng(11ULL * 100003ULL + k);
                std::vector<double> x(days);
                double y = 0;
                for (int t = 0; t < days; ++t) {
                    const double z = rng.normal();
                    y = t == 0 ? z : phi * y + a * z;          // AR(1)，方差为 1
                    x[t] = sr_daily + y;
                }
                naive += mean(x) / sd(x) * std::sqrt(252.0);
                std::vector<double> ann(years, 0.0);
                for (int t = 0; t < days; ++t) ann[t / 252] += x[t];
                truth += mean(ann) / sd(ann);
            }
            std::printf("phi %.1f naive %.4f annual %.4f lo %.4f\n", phi, naive / trials, truth / trials, 2.0 * lo_factor(phi));
        }
    } else if (mode == "tail") {
        const int years = 10, days = 252 * years, trials = 200;
        const double pi = 0.01, jump = 6.0, m = 2.0 / std::sqrt(252.0);
        const double a = std::sqrt(1 - jump * jump * pi * (1 - pi));
        double acc[2][4] = {{0}};
        for (int k = 0; k < trials; ++k) {
            SplitMix64 gz(5ULL * 100003ULL + k), gu(5ULL * 100003ULL + k + 50000000ULL);
            std::vector<double> xa(days), xb(days);
            for (int t = 0; t < days; ++t) {
                const double z = gz.normal(), u = gu.uniform();
                xa[t] = m + z;
                xb[t] = m + a * z - jump * ((u < pi ? 1.0 : 0.0) - pi);
            }
            for (int s = 0; s < 2; ++s) {
                std::vector<double>& x = s == 0 ? xa : xb;
                const double mu = mean(x);
                double m2 = 0, m3 = 0;
                for (double v : x) { m2 += (v - mu) * (v - mu); m3 += (v - mu) * (v - mu) * (v - mu); }
                m2 /= days; m3 /= days;
                double cum = 0, peak = 0, mdd = 0;                // 最大回撤：从历史最高点跌下来的最大幅度
                for (double v : x) { cum += v; peak = std::max(peak, cum); mdd = std::max(mdd, peak - cum); }
                std::vector<double> sorted = x;
                std::sort(sorted.begin(), sorted.end());
                const double h = 0.01 * (days - 1);                // numpy 默认的线性插值分位数
                const int lo = static_cast<int>(std::floor(h));
                const double q01 = sorted[lo] + (h - lo) * (sorted[lo + 1] - sorted[lo]);
                acc[s][0] += m3 / std::pow(m2, 1.5); acc[s][1] += sorted[0]; acc[s][2] += q01; acc[s][3] += mdd;
            }
        }
        for (int s = 0; s < 2; ++s)
            std::printf("%s skew %+.4f worst %+.4f q01 %+.4f maxdd %.4f\n", s == 0 ? "A" : "B",
                        acc[s][0] / trials, acc[s][1] / trials, acc[s][2] / trials, acc[s][3] / trials);
    }
    return 0;
}
