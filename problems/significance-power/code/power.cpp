// 第 88 题：用蒙特卡洛算一元回归斜率检验的检验力（C++17，只用标准库）。
// 和 Python 用同一串随机数（splitmix64 + Box–Muller），拒绝次数逐个相同。
// 用法（stdin）：每行 "n rho reps seed"，输出拒绝的比例、显著时 |b̂| 的平均、正态近似的检验力
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

constexpr double Z975 = 1.959963984540054;            // 双侧 5% 的临界值

class Normals {                                        // 按顺序产生标准正态数，和 Python 的 normals 一致
public:
    explicit Normals(uint64_t seed) : s_(seed) {}
    double next() {
        const double u1 = (static_cast<double>(raw() >> 11) + 1.0) * std::ldexp(1.0, -53);
        const double u2 = static_cast<double>(raw() >> 11) * std::ldexp(1.0, -53);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::acos(-1.0) * u2);
    }
private:
    uint64_t raw() {
        uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint64_t s_;
};

struct Fit { double b, se, t; };

Fit slope_t(const std::vector<double>& x, const std::vector<double>& y) {
    const double n = static_cast<double>(x.size());
    double mx = 0, my = 0;
    for (size_t i = 0; i < x.size(); ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double sxx = 0, sxy = 0;
    for (size_t i = 0; i < x.size(); ++i) { sxx += (x[i] - mx) * (x[i] - mx); sxy += (x[i] - mx) * (y[i] - my); }
    const double b = sxy / sxx;                       // 斜率
    double sse = 0;
    for (size_t i = 0; i < x.size(); ++i) { const double e = (y[i] - my) - b * (x[i] - mx); sse += e * e; }
    const double se = std::sqrt(sse / (n - 2) / sxx);  // 斜率的标准误
    return {b, se, b / se};
}

double Phi(double x) { return 0.5 * (1 + std::erf(x / std::sqrt(2.0))); }

int main() {
    int n, reps;
    double rho;
    uint64_t seed;
    while (std::cin >> n >> rho >> reps >> seed) {
        Normals g(seed);
        const double b_true = rho / std::sqrt(1 - rho * rho);
        std::vector<double> x(static_cast<size_t>(n)), y(static_cast<size_t>(n));
        int rej = 0;
        double sum_abs_b = 0;
        for (int r = 0; r < reps; ++r) {
            for (auto& v : x) v = g.next();            // 前 n 个是 x
            for (int i = 0; i < n; ++i) y[static_cast<size_t>(i)] = b_true * x[static_cast<size_t>(i)] + g.next();   // 后 n 个是噪声
            const Fit f = slope_t(x, y);
            if (std::fabs(f.t) > Z975) {               // 显著
                ++rej;
                sum_abs_b += std::fabs(f.b);
            }
        }
        const double delta = std::sqrt(static_cast<double>(n)) * rho / std::sqrt(1 - rho * rho);   // 非中心参数
        std::printf("n %d rho %.3f reject %.6f mean_abs_b_sig %.10f power_normal %.6f\n", n, rho,
                    static_cast<double>(rej) / reps, rej ? sum_abs_b / rej : 0.0, Phi(delta - Z975) + Phi(-delta - Z975));
    }
    return 0;
}
