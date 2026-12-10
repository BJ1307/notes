// 第 77 题：竖直距离（OLS）、反向回归、垂直距离（TLS）、Deming 回归的斜率（C++17，只用标准库）。
// 都只需要三个二阶矩 s_xx、s_yy、s_xy，一遍扫描就够，O(n) 时间、O(1) 内存。
// 用法（stdin）：
//   fit N DELTA x1 y1 ... xN yN     对给定的数据算四个斜率
//   sim N SLOPE SDX SDY SEED        生成"x 有测量误差"的数据（和 Python 相同的随机数）再算
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

std::vector<double> normals(uint64_t seed, size_t n) {     // splitmix64 + Box–Muller，和 Python 的 normals 相同
    std::vector<double> out(n);
    uint64_t s = seed;
    auto next = [&s]() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    const double pi = std::acos(-1.0);
    for (size_t i = 0; i < n; ++i) {
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * std::ldexp(1.0, -53);
        const double u2 = static_cast<double>(next() >> 11) * std::ldexp(1.0, -53);
        out[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * pi * u2);
    }
    return out;
}

struct Moments {
    double sxx, syy, sxy;
};

Moments moments(const std::vector<double>& x, const std::vector<double>& y) {
    const double n = static_cast<double>(x.size());
    double mx = 0, my = 0;
    for (size_t i = 0; i < x.size(); ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    Moments m{0, 0, 0};
    for (size_t i = 0; i < x.size(); ++i) {                 // 先求均值再求中心矩，数值更稳
        const double dx = x[i] - mx, dy = y[i] - my;
        m.sxx += dx * dx; m.syy += dy * dy; m.sxy += dx * dy;
    }
    m.sxx /= n; m.syy /= n; m.sxy /= n;
    return m;
}

double deming(const Moments& m, double delta) {             // delta = 1 时就是 TLS
    const double d = m.syy - delta * m.sxx;
    return (d + std::sqrt(d * d + 4.0 * delta * m.sxy * m.sxy)) / (2.0 * m.sxy);
}

void report(const std::vector<double>& x, const std::vector<double>& y, double delta) {
    const Moments m = moments(x, y);
    std::printf("ols %.10f reverse %.10f tls %.10f deming %.10f\n",
                m.sxy / m.sxx,                              // 竖直距离
                m.syy / m.sxy,                              // x 对 y 回归，再换算
                deming(m, 1.0),                             // 垂直距离
                deming(m, delta));                          // 误差方差之比已知
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "fit") {
        size_t n;
        double delta;
        std::cin >> n >> delta;
        std::vector<double> x(n), y(n);
        for (size_t i = 0; i < n; ++i) std::cin >> x[i] >> y[i];
        report(x, y, delta);
    } else if (mode == "sim") {
        size_t n;
        double slope, sdx, sdy;
        uint64_t seed;
        std::cin >> n >> slope >> sdx >> sdy >> seed;
        const auto z = normals(seed, 3 * n);
        std::vector<double> x(n), y(n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = z[i] + sdx * z[n + i];                    // 观测到的 x = 真实的 x* + 测量误差
            y[i] = slope * z[i] + sdy * z[2 * n + i];        // y = slope · x* + 误差
        }
        report(x, y, (sdy / sdx) * (sdy / sdx));
    }
    return 0;
}
