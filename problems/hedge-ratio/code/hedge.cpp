// 第 93 题：对冲比例的几种估计、交换 A/B 的对称性、滚动窗口的样本外对冲效果（C++17，只用标准库）。
// 用法（stdin）：
//   ratios n seed      两因子模型的日收益，输出 OLS(A|B)、1/OLS(B|A)、RMA、TLS、相关系数和两个斜率的乘积
//   rolling n seed W…  β 随时间漂移的数据，每个窗口长度 W 输出样本外的对冲后方差（窗口个数写在 W 前面）
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;

static uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

Vec normals(uint64_t seed, size_t n) {
    Vec out(n);
    for (size_t k = 0; k < n; ++k) {
        const uint64_t a = mix(seed + (2 * k + 1) * 0x9E3779B97F4A7C15ULL);
        const uint64_t b = mix(seed + (2 * k + 2) * 0x9E3779B97F4A7C15ULL);
        const double u1 = (static_cast<double>(a >> 11) + 1.0) * std::ldexp(1.0, -53);
        const double u2 = static_cast<double>(b >> 11) * std::ldexp(1.0, -53);
        out[k] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    }
    return out;
}

struct Mom { double saa, sbb, sab; };

// [lo, hi) 这一段的方差和协方差（除以长度，和 numpy 的 ddof=0 一致）
Mom moments(const Vec& a, const Vec& b, size_t lo, size_t hi) {
    const double n = static_cast<double>(hi - lo);
    double ma = 0, mb = 0;
    for (size_t i = lo; i < hi; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    Mom m{0, 0, 0};
    for (size_t i = lo; i < hi; ++i) {
        const double da = a[i] - ma, db = b[i] - mb;
        m.saa += da * da; m.sbb += db * db; m.sab += da * db;
    }
    m.saa /= n; m.sbb /= n; m.sab /= n;
    return m;
}

double deming(const Mom& m, double delta) {
    const double d = m.saa - delta * m.sbb;
    return (d + std::sqrt(d * d + 4 * delta * m.sab * m.sab)) / (2 * m.sab);
}

int main() {
    std::string mode;
    while (std::cin >> mode) {
        size_t n;
        uint64_t seed;
        std::cin >> n >> seed;
        if (mode == "ratios") {
            const Vec z = normals(seed, 3 * n);
            Vec a(n), b(n);
            for (size_t i = 0; i < n; ++i) {
                a[i] = 1.0 * z[i] + 1.0 * z[n + i];          // a = 1.0·f + 1.0·εa
                b[i] = 0.8 * z[i] + 0.5 * z[2 * n + i];      // b = 0.8·f + 0.5·εb
            }
            const Mom m = moments(a, b, 0, n);
            const double rho = m.sab / std::sqrt(m.saa * m.sbb);
            const double ols_ab = m.sab / m.sbb, ols_ba = m.sab / m.saa;
            std::printf("OLS_AB %.10f inv_OLS_BA %.10f RMA %.10f TLS %.10f rho %.10f product %.10f\n",
                        ols_ab, 1 / ols_ba, std::copysign(std::sqrt(m.saa / m.sbb), rho), deming(m, 1.0), rho,
                        ols_ab * ols_ba);
        } else {
            size_t k;
            std::cin >> k;
            std::vector<size_t> windows(k);
            for (auto& w : windows) std::cin >> w;
            const Vec z = normals(seed, 4 * n);
            Vec beta(n), a(n), b(n);
            double acc = 1.0;
            for (size_t i = 0; i < n; ++i) {
                acc += 0.01 * z[i];                          // β 的随机游走
                beta[i] = acc + (i >= n / 2 ? 0.4 : 0.0);     // 中间跳一次
                b[i] = z[n + i];
                a[i] = beta[i] * b[i] + 0.6 * z[2 * n + i];
            }
            const size_t start = *std::max_element(windows.begin(), windows.end());
            for (size_t W : windows) {
                double s = 0;
                for (size_t t = start; t < n; ++t) {
                    const Mom m = moments(a, b, t - W, t);    // 只用过去 W 天
                    const double h = m.sab / m.sbb;
                    const double r = a[t] - h * b[t];
                    s += r * r;
                }
                std::printf("W %zu oos_var %.10f\n", W, s / (n - start));
            }
        }
    }
    return 0;
}
