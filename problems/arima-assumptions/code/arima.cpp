// 第 97 题：时间序列诊断（C++17，只用标准库）。
// 输入：n L，然后 n 个数。输出：1..L 阶自相关、偏自相关（Durbin–Levinson）、Ljung–Box Q，以及 AR(1) 的 OLS 估计。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    size_t n, L;
    std::cin >> n >> L;
    std::vector<double> y(n);
    for (auto& v : y) std::cin >> v;
    double m = 0;
    for (double v : y) m += v;
    m /= n;
    std::vector<double> r(L + 1);
    double g0 = 0;
    for (double v : y) g0 += (v - m) * (v - m);
    for (size_t k = 0; k <= L; ++k) {                 // r_k = Σ(y_t − ȳ)(y_{t−k} − ȳ) / Σ(y_t − ȳ)²
        double g = 0;
        for (size_t t = k; t < n; ++t) g += (y[t] - m) * (y[t - k] - m);
        r[k] = g / g0;
    }
    std::vector<double> phi, pac(L + 1, 1.0);
    for (size_t k = 1; k <= L; ++k) {                 // Durbin–Levinson 递推
        double num = r[k], den = 1.0;
        for (size_t j = 0; j + 1 < k; ++j) { num -= phi[j] * r[k - 1 - j]; den -= phi[j] * r[j + 1]; }
        const double a = num / den;
        std::vector<double> nxt(k);
        for (size_t j = 0; j + 1 < k; ++j) nxt[j] = phi[j] - a * phi[k - 2 - j];
        nxt[k - 1] = a;
        phi = nxt;
        pac[k] = a;
    }
    double Q = 0;
    for (size_t k = 1; k <= L; ++k) Q += r[k] * r[k] / (n - k);
    Q *= n * (n + 2.0);
    // AR(1)：y_t = c + φ y_{t−1} + e_t
    double m0 = 0, m1 = 0;
    for (size_t t = 1; t < n; ++t) { m0 += y[t - 1]; m1 += y[t]; }
    m0 /= (n - 1); m1 /= (n - 1);
    double sxx = 0, sxy = 0;
    for (size_t t = 1; t < n; ++t) { sxx += (y[t - 1] - m0) * (y[t - 1] - m0); sxy += (y[t - 1] - m0) * (y[t] - m1); }
    const double ph = sxy / sxx, c = m1 - ph * m0;
    double sse = 0;
    for (size_t t = 1; t < n; ++t) { const double e = y[t] - c - ph * y[t - 1]; sse += e * e; }
    const double se = std::sqrt(sse / (n - 3) / sxx);
    for (size_t k = 1; k <= L; ++k) std::printf("lag %zu acf %+.6f pacf %+.6f\n", k, r[k], pac[k]);
    std::printf("ljung_box %.6f\nar1 c %+.6f phi %.6f se %.6f t_vs_1 %.4f\n", Q, c, ph, se, (ph - 1) / se);
    return 0;
}
