// 第 56 题：胜率 ±2% 的置信区间要多少笔交易。和 winrate.py 做同样的计算和模拟。输入一行：模式
//   table                    n = z²p(1−p)/E² 的表（p = 0.5）
//   cp N K                   Clopper–Pearson 精确区间
//   nexact                   精确区间半宽 ≤ 2% 需要的最小 n
//   iid P N REPS SEED        独立交易：p̂ ± 2% 的覆盖率、Wald 95% 区间的覆盖率
//   markov RHO N REPS SEED   相邻交易相关 ρ：p̂ 落在 0.5 ± 2% 内的比例、p̂ 的标准差
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

const double Z95 = 1.959963984540054;

struct SplitMix64 {
    std::uint64_t s;
    explicit SplitMix64(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53; }   // (0, 1]
};

// P(X ≤ k)，X ~ Binomial(n, p)：对数空间算每一项
double binom_cdf_le(int k, int n, double p) {
    if (p <= 0) return 1.0;
    if (p >= 1) return k >= n ? 1.0 : 0.0;
    const double lp = std::log(p), lq = std::log(1 - p), ln = std::lgamma(n + 1.0);
    double s = 0;
    for (int i = 0; i <= k; ++i) s += std::exp(ln - std::lgamma(i + 1.0) - std::lgamma(n - i + 1.0) + i * lp + (n - i) * lq);
    return std::min(s, 1.0);
}

// Clopper–Pearson：二分法解 P(X ≥ k | L) = α/2 和 P(X ≤ k | U) = α/2
std::pair<double, double> clopper_pearson(int k, int n, double alpha = 0.05) {
    double lo = 0.0, hi = 1.0;
    if (k > 0) {
        double a = 0.0, b = static_cast<double>(k) / n;
        for (int it = 0; it < 60; ++it) {
            const double m = (a + b) / 2;
            if (1 - binom_cdf_le(k - 1, n, m) < alpha / 2) a = m; else b = m;
        }
        lo = (a + b) / 2;
    }
    if (k < n) {
        double a = static_cast<double>(k) / n, b = 1.0;
        for (int it = 0; it < 60; ++it) {
            const double m = (a + b) / 2;
            if (binom_cdf_le(k, n, m) > alpha / 2) a = m; else b = m;
        }
        hi = (a + b) / 2;
    }
    return {lo, hi};
}

// 二项分布累积分布表，逐项累加
std::vector<double> cdf_table(int n, double p) {
    std::vector<double> c(n + 1);
    const double lp = std::log(p), lq = std::log(1 - p), ln = std::lgamma(n + 1.0);
    double s = 0;
    for (int k = 0; k <= n; ++k) { s += std::exp(ln - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0) + k * lp + (n - k) * lq); c[k] = s; }
    return c;
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "table") {
        const double zs[3] = {1.6448536269514722, 1.959963984540054, 2.5758293035489004};
        const double Es[4] = {0.01, 0.02, 0.03, 0.05};
        for (double E : Es) {
            std::printf("E %.2f", E);
            for (double z : zs) std::printf(" %d", static_cast<int>(std::ceil(z * z * 0.25 / (E * E) - 1e-9)));
            std::printf("\n");
        }
    } else if (mode == "cp") {
        int n, k; std::cin >> n >> k;
        const auto ci = clopper_pearson(k, n);
        std::printf("cp %.12f %.12f\n", ci.first, ci.second);
    } else if (mode == "nexact") {
        int n = 2400;
        while (true) {
            const auto ci = clopper_pearson(n / 2, n);
            if ((ci.second - ci.first) / 2 <= 0.02) break;
            ++n;
        }
        std::printf("nexact %d\n", n);
    } else if (mode == "iid") {
        double p; int n, reps; std::uint64_t seed;
        std::cin >> p >> n >> reps >> seed;
        const auto cdf = cdf_table(n, p);
        SplitMix64 g(seed);
        int fixed = 0, wald = 0;
        for (int r = 0; r < reps; ++r) {
            const double u = g.uniform();
            const int k = std::min(static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin()), n);
            const double ph = static_cast<double>(k) / n;
            fixed += std::fabs(ph - p) <= 0.02;
            wald += std::fabs(ph - p) <= Z95 * std::sqrt(ph * (1 - ph) / n);
        }
        std::printf("iid %.6f %.6f\n", static_cast<double>(fixed) / reps, static_cast<double>(wald) / reps);
    } else if (mode == "markov") {
        double rho; int n, reps; std::uint64_t seed;
        std::cin >> rho >> n >> reps >> seed;
        const double stay = (1 + rho) / 2;
        SplitMix64 g(seed);
        std::vector<char> state(reps);
        std::vector<int> wins(reps, 0);
        for (int r = 0; r < reps; ++r) { state[r] = g.uniform() <= 0.5; wins[r] = state[r]; }   // 第一笔
        for (int t = 1; t < n; ++t)                                                             // 之后每笔：保持或翻转
            for (int r = 0; r < reps; ++r) {
                if (!(g.uniform() <= stay)) state[r] = !state[r];
                wins[r] += state[r];
            }
        int inside = 0;
        double s = 0, s2 = 0;
        for (int r = 0; r < reps; ++r) {
            const double ph = static_cast<double>(wins[r]) / n;
            inside += std::fabs(ph - 0.5) <= 0.02;
            s += ph; s2 += ph * ph;
        }
        const double m = s / reps;
        std::printf("markov %.6f %.10f\n", static_cast<double>(inside) / reps, std::sqrt((s2 - reps * m * m) / (reps - 1)));
    }
    return 0;
}
