// 第 39 题：抛 n 枚公平硬币，正面至少 k 个的概率
// 输入：n k_min trials
// 输出：精确值（n ≤ 126 时用 128 位整数精确求和）、逐行递推的双精度值、正态近似（有/无连续性修正）、
//       切尔诺夫上界、霍夫丁上界、模拟

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

using u128 = unsigned __int128;

int main() {
    int n, k_min;
    long long trials;
    std::cin >> n >> k_min >> trials;

    // 1. 精确：杨辉三角算出第 n 行的组合数 C(n, k)，再把 k ≥ k_min 的加起来。C(126, 63) < 2^128，n 再大就会溢出
    if (n <= 126) {
        std::vector<u128> row(n + 1, 0);
        row[0] = 1;
        for (int i = 1; i <= n; ++i)
            for (int k = i; k >= 1; --k) row[k] += row[k - 1];   // 从后往前加，原地得到下一行
        u128 num = 0;
        for (int k = k_min; k <= n; ++k) num += row[k];
        const long double p = static_cast<long double>(num) / std::ldexp(1.0L, n);   // 除以 2^n
        const unsigned long long hi = static_cast<unsigned long long>(num >> 64);
        const unsigned long long lo = static_cast<unsigned long long>(num);
        std::printf("exact          %.12Lf   (numerator = %llu * 2^64 + %llu, denominator = 2^%d)\n", p, hi, lo, n);
    }

    // 2. 递推：每一行都除以 2，概率一直在 [0, 1] 里，不会溢出，任何 n 都能算
    std::vector<double> prob(n + 1, 0.0);
    prob[0] = 1.0;
    for (int i = 1; i <= n; ++i)
        for (int k = i; k >= 0; --k) prob[k] = 0.5 * prob[k] + (k ? 0.5 * prob[k - 1] : 0.0);
    double tail = 0;
    for (int k = k_min; k <= n; ++k) tail += prob[k];
    std::printf("recursion      %.12f\n", tail);

    // 3. 正态近似：均值 n/2，标准差 √n / 2；P(Z > z) = erfc(z/√2)/2
    const double mu = n / 2.0, sd = std::sqrt(static_cast<double>(n)) / 2.0;
    auto upper = [](double z) { return 0.5 * std::erfc(z / std::sqrt(2.0)); };
    std::printf("normal_cc      %.12f   (z = %.3f)\n", upper((k_min - 0.5 - mu) / sd), (k_min - 0.5 - mu) / sd);
    std::printf("normal_no_cc   %.12f   (z = %.3f)\n", upper((k_min - mu) / sd), (k_min - mu) / sd);

    // 4. 上界
    const double a = static_cast<double>(k_min) / n;
    const double kl = a * std::log(2 * a) + (1 - a) * std::log(2 * (1 - a));
    std::printf("chernoff_bound %.12f\n", std::exp(-n * kl));
    const double t = k_min - mu;
    std::printf("hoeffding      %.12f\n", std::exp(-2 * t * t / n));

    // 5. 模拟：每次抛 n 枚。随机数用 splitmix64（简单、各个二进制位质量都好；
    //    xorshift 这类生成器的低位和相邻输出有相关性，这里实测会让结果偏低好几个标准误）
    std::uint64_t state = 20261210ULL;
    auto next = [&state]() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    long long hit = 0;
    for (long long r = 0; r < trials; ++r) {
        int heads = 0, left = n;
        while (left > 0) {
            const std::uint64_t x = next();
            const int take = left < 64 ? left : 64;      // 一个 64 位随机数当 64 枚硬币用
            const std::uint64_t bits = take == 64 ? x : (x & ((1ULL << take) - 1));
            heads += __builtin_popcountll(bits);
            left -= take;
        }
        if (heads >= k_min) ++hit;
    }
    std::printf("simulation     %.6f   (%lld trials, std err %.6f)\n", double(hit) / trials, trials,
                std::sqrt(tail * (1 - tail) / trials));
    return 0;
}
