// 第 92 题：同一组数据上，带 / 不带截距的 OLS 和两种岭回归的样本内 R²（C++17，只用标准库）。
// 用法（stdin）："n seed mean slope λ1 λ2 … λm"，λ 的个数由行尾决定（这里固定读 5 个）。
// 数据：x = 前 n 个正态数，y = mean + slope·x + 后 n 个正态数（和 Python 的 make_offset_data 一致）。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

static uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 和 numpy 向量化版本一致：第 i 个（从 1 数）64 位数是 mix(seed + i·黄金常数)
std::vector<double> normals(uint64_t seed, size_t n) {
    std::vector<double> out(n);
    for (size_t k = 0; k < n; ++k) {
        const uint64_t a = mix(seed + (2 * k + 1) * 0x9E3779B97F4A7C15ULL);
        const uint64_t b = mix(seed + (2 * k + 2) * 0x9E3779B97F4A7C15ULL);
        const double u1 = (static_cast<double>(a >> 11) + 1.0) * std::ldexp(1.0, -53);
        const double u2 = static_cast<double>(b >> 11) * std::ldexp(1.0, -53);
        out[k] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    }
    return out;
}

struct Fit { double a, b; };

// 一元的情形可以直接写出 2×2 方程组的解
Fit ridge_centered(const std::vector<double>& x, const std::vector<double>& y, double lam) {
    double mx = 0, my = 0;
    for (size_t i = 0; i < x.size(); ++i) { mx += x[i]; my += y[i]; }
    mx /= x.size(); my /= y.size();
    double sxx = 0, sxy = 0;
    for (size_t i = 0; i < x.size(); ++i) { sxx += (x[i] - mx) * (x[i] - mx); sxy += (x[i] - mx) * (y[i] - my); }
    const double b = sxy / (sxx + lam);              // 只惩罚斜率
    return {my - mx * b, b};
}

Fit ridge_all(const std::vector<double>& x, const std::vector<double>& y, double lam) {
    const double n = static_cast<double>(x.size());
    double sx = 0, sxx = 0, sy = 0, sxy = 0;
    for (size_t i = 0; i < x.size(); ++i) { sx += x[i]; sxx += x[i] * x[i]; sy += y[i]; sxy += x[i] * y[i]; }
    // [[n + λ, sx], [sx, sxx + λ]] · [a, b] = [sy, sxy]，截距和斜率都加 λ
    const double a11 = n + lam, a12 = sx, a22 = sxx + lam, det = a11 * a22 - a12 * a12;
    return {(a22 * sy - a12 * sxy) / det, (a11 * sxy - a12 * sy) / det};
}

double r2(const std::vector<double>& x, const std::vector<double>& y, Fit f) {
    double my = 0;
    for (double v : y) my += v;
    my /= y.size();
    double sse = 0, sst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double r = y[i] - f.a - f.b * x[i];
        sse += r * r;
        sst += (y[i] - my) * (y[i] - my);
    }
    return 1.0 - sse / sst;
}

int main() {
    size_t n;
    uint64_t seed;
    double mean, slope;
    while (std::cin >> n >> seed >> mean >> slope) {
        std::vector<double> lams(5);
        for (auto& l : lams) std::cin >> l;
        const auto z = normals(seed, 2 * n);
        std::vector<double> x(z.begin(), z.begin() + n), y(n);
        for (size_t i = 0; i < n; ++i) y[i] = mean + slope * x[i] + z[n + i];
        double sxx = 0, sxy = 0;
        for (size_t i = 0; i < n; ++i) { sxx += x[i] * x[i]; sxy += x[i] * y[i]; }
        std::printf("OLS_intercept %.10f OLS_origin %.10f\n", r2(x, y, ridge_centered(x, y, 0.0)),
                    r2(x, y, Fit{0.0, sxy / sxx}));
        for (double lam : lams) {
            const Fit c = ridge_centered(x, y, lam), a = ridge_all(x, y, lam);
            std::printf("lam %g centered %.10f all %.10f intercept_all %.6f\n", lam, r2(x, y, c), r2(x, y, a), a.a);
        }
    }
    return 0;
}
