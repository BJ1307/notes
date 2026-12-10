// 第 57 题：什么是 p 值。和 pvalue.py 同样的计算、同一串随机数。输入一行：模式
//   coin N K        抛 N 次得到 K 次正面：双侧和单侧的精确 p 值
//   sim EFFECT N REPS SEED    模拟 REPS 次 z 检验，输出 p 值落在 10 个区间的个数，以及 p < 0.05 的比例
//   hack M N REPS SEED        每次研究试 M 个无用信号，至少一个 p < 0.05 的比例
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

const double PI = std::acos(-1.0);

struct SplitMix64 {
    std::uint64_t s;
    explicit SplitMix64(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double normal() {
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53;
        const double u2 = static_cast<double>(next() >> 11) * 0x1.0p-53;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

// 组合数 C(n, k)：用 double 逐项相乘，n ≤ 60 时足够精确
double choose(int n, int k) {
    double c = 1;
    for (int i = 1; i <= k; ++i) c = c * (n - k + i) / i;
    return c;
}

// 双侧 p 值 = erfc(|z| / √2) = 2(1 − Φ(|z|))
double z_pvalue(double z) { return std::erfc(std::fabs(z) / std::sqrt(2.0)); }

// 一次 z 检验：n 个 N(effect, 1) 的观测，z = 样本均值 × √n
double one_test(SplitMix64& g, double effect, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += g.normal() + effect;
    return z_pvalue(s / n * std::sqrt(static_cast<double>(n)));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "coin") {
        int n, k;
        std::cin >> n >> k;
        std::vector<double> pm(n + 1);
        for (int i = 0; i <= n; ++i) pm[i] = choose(n, i) / std::pow(2.0, n);   // 公平硬币：每种结果 C(n,i)/2^n
        double two = 0, greater = 0;
        for (int i = 0; i <= n; ++i) {
            if (pm[i] <= pm[k] * (1 + 1e-12)) two += pm[i];                    // 和观测一样不可能或更不可能
            if (i >= k) greater += pm[i];                                       // 至少 k 次正面
        }
        std::printf("two %.10f greater %.10f\n", two, greater);
    } else if (mode == "sim") {
        double effect; int n, reps; std::uint64_t seed;
        std::cin >> effect >> n >> reps >> seed;
        SplitMix64 g(seed);
        std::vector<int> hist(10, 0);
        int sig = 0;
        for (int r = 0; r < reps; ++r) {
            const double p = one_test(g, effect, n);
            int b = static_cast<int>(p * 10);
            if (b > 9) b = 9;
            ++hist[b];
            sig += p < 0.05;
        }
        std::printf("hist");
        for (int c : hist) std::printf(" %d", c);
        std::printf(" sig %.6f\n", static_cast<double>(sig) / reps);
    } else if (mode == "hack") {
        int m, n, reps; std::uint64_t seed;
        std::cin >> m >> n >> reps >> seed;
        SplitMix64 g(seed);
        int found = 0;
        for (int r = 0; r < reps; ++r) {
            bool any = false;
            for (int j = 0; j < m; ++j) any = (one_test(g, 0.0, n) < 0.05) || any;   // 注意：每个检验都要做完，随机数才对得上
            found += any;
        }
        std::printf("hack %.6f\n", static_cast<double>(found) / reps);
    }
    return 0;
}
