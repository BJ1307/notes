// 第 61 题：配对检验 vs 不配对检验的检验力，以及"试 M 个无效版本挑最好"的选择偏差（C++17，只用标准库）。
// 用法（stdin 一行）：
//   power T MU_D SIGMA SIGMA_D REPS SEED   两种检验各自 t > 1.96 的比例
//   maxnoise M T REPS SEED                 M 个纯噪声版本里最大 t 的平均值，以及超过 1.96、3 的比例
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;

struct SplitMix64 {                    // 和 Python 版相同：第 i 个数 = 搅拌(seed + i·GOLDEN)
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

Vec normals(uint64_t seed, size_t n) {   // Box–Muller：两个均匀数变一个正态数
    SplitMix64 g(seed);
    const double two53 = std::ldexp(1.0, -53), PI = 3.14159265358979323846;
    Vec z(n);
    for (size_t i = 0; i < n; ++i) {
        const double u1 = (static_cast<double>(g.next() >> 11) + 1.0) * two53;
        const double u2 = static_cast<double>(g.next() >> 11) * two53;
        z[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
    return z;
}

// 均值和样本方差（除以 n − 1），两遍扫描
void mean_var(const double* x, size_t n, double& m, double& v) {
    m = 0;
    for (size_t i = 0; i < n; ++i) m += x[i];
    m /= static_cast<double>(n);
    v = 0;
    for (size_t i = 0; i < n; ++i) v += (x[i] - m) * (x[i] - m);
    v /= static_cast<double>(n - 1);
}

void run_power(size_t T, double mu_d, double sigma, double sigma_d, size_t reps, uint64_t seed) {
    const Vec z = normals(seed, 2 * reps * T);        // 前一半给旧策略，后一半给改进的噪声
    size_t hit_p = 0, hit_u = 0;
    Vec a(T), b(T), d(T);
    for (size_t r = 0; r < reps; ++r) {
        for (size_t t = 0; t < T; ++t) {
            a[t] = 1.0 + sigma * z[r * T + t];                       // 旧策略每天的收益（bp）
            b[t] = a[t] + mu_d + sigma_d * z[reps * T + r * T + t];  // 新策略 = 旧的 + 改进 + 小噪声
            d[t] = b[t] - a[t];
        }
        double ma, va, mb, vb, md, vd;
        mean_var(a.data(), T, ma, va);
        mean_var(b.data(), T, mb, vb);
        mean_var(d.data(), T, md, vd);
        const double tp = md / std::sqrt(vd / static_cast<double>(T));                // 配对：看差值
        const double tu = (mb - ma) / std::sqrt((va + vb) / static_cast<double>(T));    // 不配对：当成两组独立样本
        hit_p += tp > 1.96;
        hit_u += tu > 1.96;
    }
    std::printf("power paired %.4f unpaired %.4f\n", static_cast<double>(hit_p) / reps, static_cast<double>(hit_u) / reps);
}

void run_maxnoise(size_t M, size_t T, size_t reps, uint64_t seed) {
    double sum = 0;
    size_t over2 = 0, over3 = 0;
    for (size_t r = 0; r < reps; ++r) {
        const Vec d = normals(seed + r, M * T);            // M 个版本 × T 天的差值，全是噪声
        double best = -1e300;
        for (size_t k = 0; k < M; ++k) {
            double m, v;
            mean_var(d.data() + k * T, T, m, v);
            best = std::fmax(best, m / std::sqrt(v / static_cast<double>(T)));
        }
        sum += best;
        over2 += best > 1.96;
        over3 += best > 3.0;
    }
    std::printf("maxnoise mean %.4f over1.96 %.4f over3 %.4f\n", sum / reps, static_cast<double>(over2) / reps,
                static_cast<double>(over3) / reps);
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "power") {
        size_t T, reps; double mu_d, sigma, sigma_d; uint64_t seed;
        std::cin >> T >> mu_d >> sigma >> sigma_d >> reps >> seed;
        run_power(T, mu_d, sigma, sigma_d, reps, seed);
    } else if (mode == "maxnoise") {
        size_t M, T, reps; uint64_t seed;
        std::cin >> M >> T >> reps >> seed;
        run_maxnoise(M, T, reps, seed);
    }
    return 0;
}
