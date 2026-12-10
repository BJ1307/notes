// 第 74 题：逻辑回归、泊松回归、Huber 回归、分位数回归的从零实现（C++17，只用标准库）。
// 数据和 Python 版用同样的随机数生成，结果逐位接近。
// 用法（stdin 一行）：logistic N SEED | poisson N SEED | huber N SEED | quantile N SEED TAU | ols_heavy N SEED
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;

std::vector<uint64_t> splitmix(uint64_t seed, size_t n) {
    std::vector<uint64_t> o(n);
    uint64_t s = seed;
    for (auto& v : o) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        v = z ^ (z >> 31);
    }
    return o;
}
const double kTwo53 = std::ldexp(1.0, -53);
Vec uniforms(uint64_t seed, size_t n) {
    auto o = splitmix(seed, n);
    Vec u(n);
    for (size_t i = 0; i < n; ++i) u[i] = (static_cast<double>(o[i] >> 11) + 1.0) * kTwo53;
    return u;
}
Vec normals(uint64_t seed, size_t n) {
    auto o = splitmix(seed, 2 * n);
    Vec z(n);
    const double PI = 3.14159265358979323846;
    for (size_t i = 0; i < n; ++i) {
        const double u1 = (static_cast<double>(o[2 * i] >> 11) + 1.0) * kTwo53;
        const double u2 = static_cast<double>(o[2 * i + 1] >> 11) * kTwo53;
        z[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
    return z;
}

// 解 A b = c（A 是 p×p，高斯消元加部分主元）
Vec solve(std::vector<Vec> A, Vec c) {
    const size_t p = c.size();
    for (size_t k = 0; k < p; ++k) {
        size_t piv = k;
        for (size_t i = k + 1; i < p; ++i) if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
        std::swap(A[k], A[piv]); std::swap(c[k], c[piv]);
        for (size_t i = k + 1; i < p; ++i) {
            const double f = A[i][k] / A[k][k];
            for (size_t j = k; j < p; ++j) A[i][j] -= f * A[k][j];
            c[i] -= f * c[k];
        }
    }
    Vec b(p);
    for (size_t i = p; i-- > 0;) {
        double s = c[i];
        for (size_t j = i + 1; j < p; ++j) s -= A[i][j] * b[j];
        b[i] = s / A[i][i];
    }
    return b;
}

// 一元带截距：每行 (1, x)。加权最小二乘：解 Σ w x xᵀ b = Σ w x t
Vec wls(const Vec& x, const Vec& t, const Vec& w) {
    std::vector<Vec> A(2, Vec(2, 0.0));
    Vec c(2, 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
        const double r[2] = {1.0, x[i]};
        for (int a = 0; a < 2; ++a) {
            c[a] += w[i] * r[a] * t[i];
            for (int b = 0; b < 2; ++b) A[a][b] += w[i] * r[a] * r[b];
        }
    }
    return solve(A, c);
}

Vec logistic(const Vec& x, const Vec& y) {                 // 牛顿法：每步一个加权最小二乘
    Vec b{0.0, 0.0};
    for (int it = 0; it < 50; ++it) {
        std::vector<Vec> H(2, Vec(2, 0.0));
        Vec g(2, 0.0);
        for (size_t i = 0; i < x.size(); ++i) {
            const double r[2] = {1.0, x[i]};
            const double p = 1.0 / (1.0 + std::exp(-(b[0] + b[1] * x[i])));
            const double w = p * (1 - p);
            for (int a = 0; a < 2; ++a) {
                g[a] += r[a] * (y[i] - p);                  // 梯度 Xᵀ(y − p)
                for (int c = 0; c < 2; ++c) H[a][c] += w * r[a] * r[c];   // XᵀWX
            }
        }
        const Vec step = solve(H, g);
        b[0] += step[0]; b[1] += step[1];
        if (std::max(std::fabs(step[0]), std::fabs(step[1])) < 1e-12) break;
    }
    return b;
}

Vec poisson(const Vec& x, const Vec& y) {
    double mean = 0;
    for (double v : y) mean += v;
    mean /= static_cast<double>(y.size());
    Vec b{std::log(std::max(mean, 1e-9)), 0.0};
    for (int it = 0; it < 50; ++it) {
        std::vector<Vec> H(2, Vec(2, 0.0));
        Vec g(2, 0.0);
        for (size_t i = 0; i < x.size(); ++i) {
            const double r[2] = {1.0, x[i]};
            const double mu = std::exp(b[0] + b[1] * x[i]);
            for (int a = 0; a < 2; ++a) {
                g[a] += r[a] * (y[i] - mu);
                for (int c = 0; c < 2; ++c) H[a][c] += mu * r[a] * r[c];
            }
        }
        const Vec step = solve(H, g);
        b[0] += step[0]; b[1] += step[1];
        if (std::max(std::fabs(step[0]), std::fabs(step[1])) < 1e-12) break;
    }
    return b;
}

double median(Vec v) {                                       // 和 numpy 一样：偶数个时取中间两个的平均
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

Vec huber(const Vec& x, const Vec& y, double c = 1.345) {
    Vec w(x.size(), 1.0);
    Vec b = wls(x, y, w);                                    // 从 OLS 出发
    for (int it = 0; it < 200; ++it) {
        Vec r(x.size());
        for (size_t i = 0; i < x.size(); ++i) r[i] = y[i] - b[0] - b[1] * x[i];
        const double m = median(r);
        Vec dev(r.size());
        for (size_t i = 0; i < r.size(); ++i) dev[i] = std::fabs(r[i] - m);
        const double s = median(dev) / 0.6744897501960817;  // 用 MAD 估计尺度
        for (size_t i = 0; i < r.size(); ++i) w[i] = std::min(1.0, c / std::max(std::fabs(r[i] / s), 1e-12));
        const Vec nb = wls(x, y, w);
        const bool done = std::max(std::fabs(nb[0] - b[0]), std::fabs(nb[1] - b[1])) < 1e-10;
        b = nb;
        if (done) break;
    }
    return b;
}

Vec quantile(const Vec& x, const Vec& y, double tau) {
    Vec w(x.size(), 1.0);
    Vec b = wls(x, y, w);
    for (int it = 0; it < 500; ++it) {
        for (size_t i = 0; i < x.size(); ++i) {
            const double r = y[i] - b[0] - b[1] * x[i];
            w[i] = (r >= 0 ? tau : 1 - tau) / std::max(std::fabs(r), 1e-6);   // |u| ≈ u²/|u|
        }
        const Vec nb = wls(x, y, w);
        const bool done = std::max(std::fabs(nb[0] - b[0]), std::fabs(nb[1] - b[1])) < 1e-9;
        b = nb;
        if (done) break;
    }
    return b;
}

// ---- 和 Python 一样的数据 ----
void data_fill(size_t n, uint64_t seed, Vec& x, Vec& y) {
    x = normals(seed, n);
    const Vec u = uniforms(seed + 1, n);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) y[i] = u[i] < 1.0 / (1.0 + std::exp(-(0.5 - 1.5 * x[i]))) ? 1.0 : 0.0;
}
void data_counts(size_t n, uint64_t seed, Vec& x, Vec& y) {
    x = normals(seed, n);
    const Vec u = uniforms(seed + 1, n);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double lam = std::exp(1.0 + 0.8 * x[i]);
        int k = 0;
        double p = std::exp(-lam), F = p;
        while (u[i] > F && k < 1000) { ++k; p *= lam / k; F += p; }
        y[i] = k;
    }
}
void data_heavy(size_t n, uint64_t seed, Vec& x, Vec& y, int df = 3) {
    x = normals(seed, n);
    const Vec z = normals(seed + 1, n * static_cast<size_t>(df + 1));
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double ss = 0;
        for (int j = 1; j <= df; ++j) ss += z[i * (df + 1) + j] * z[i * (df + 1) + j];
        y[i] = 1 + 2 * x[i] + z[i * (df + 1)] / std::sqrt(ss / df);
    }
    const size_t k = std::max<size_t>(1, n / 50);
    for (size_t i = 0; i < k; ++i) y[i] += 30.0;
}
void data_hetero(size_t n, uint64_t seed, Vec& x, Vec& y) {
    x = uniforms(seed, n);
    const Vec e = normals(seed + 1, n);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) { x[i] *= 3; y[i] = 1 + x[i] + (0.3 + 0.7 * x[i]) * e[i]; }
}

int main() {
    std::string mode;
    size_t n;
    uint64_t seed;
    std::cin >> mode >> n >> seed;
    Vec x, y, b;
    if (mode == "logistic") { data_fill(n, seed, x, y); b = logistic(x, y); }
    else if (mode == "poisson") { data_counts(n, seed, x, y); b = poisson(x, y); }
    else if (mode == "huber") { data_heavy(n, seed, x, y); b = huber(x, y); }
    else if (mode == "ols_heavy") { data_heavy(n, seed, x, y); b = wls(x, y, Vec(n, 1.0)); }
    else if (mode == "quantile") { double tau; std::cin >> tau; data_hetero(n, seed, x, y); b = quantile(x, y, tau); }
    std::printf("%s intercept %.8f slope %.8f\n", mode.c_str(), b[0], b[1]);
    return 0;
}
