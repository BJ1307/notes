// 第 54 题追问：一元的加权最小二乘（C++17，只用标准库）。
// 输入：n，然后 n 行 x y w（w 是权重，通常是 1/方差；全取 1 就是 OLS）。输出：截距、斜率和它们的普通标准误。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    size_t n;
    std::cin >> n;
    std::vector<double> x(n), y(n), w(n);
    double sw = 0, sx = 0, sy = 0;
    for (size_t i = 0; i < n; ++i) {
        std::cin >> x[i] >> y[i] >> w[i];
        sw += w[i]; sx += w[i] * x[i]; sy += w[i] * y[i];
    }
    const double mx = sx / sw, my = sy / sw;                // 加权均值
    double sxx = 0, sxy = 0;
    for (size_t i = 0; i < n; ++i) { sxx += w[i] * (x[i] - mx) * (x[i] - mx); sxy += w[i] * (x[i] - mx) * (y[i] - my); }
    const double b = sxy / sxx, a = my - b * mx;            // 加权的“协方差 / 方差”
    double rss = 0;
    for (size_t i = 0; i < n; ++i) { const double e = y[i] - a - b * x[i]; rss += w[i] * e * e; }
    const double s2 = rss / (n - 2);                        // 加权残差的方差估计
    const double se_b = std::sqrt(s2 / sxx), se_a = std::sqrt(s2 * (1.0 / sw + mx * mx / sxx));
    std::printf("intercept %.10f se %.10f slope %.10f se %.10f\n", a, se_a, b, se_b);
    return 0;
}
