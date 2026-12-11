// 考场版：Deming 回归（δ = y 误差方差 / x 误差方差）；δ = 1 就是总体最小二乘（垂直距离）。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>
using namespace std;

pair<double, double> deming(const vector<double>& x, const vector<double>& y, double delta = 1.0) {   // (截距, 斜率)
    const size_t n = x.size();
    if (n < 2 || y.size() != n) throw invalid_argument("need n >= 2");
    double mx = 0, my = 0;
    for (size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double sxx = 0, syy = 0, sxy = 0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = x[i] - mx, dy = y[i] - my;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
    }
    if (sxy == 0) throw invalid_argument("x and y uncorrelated: slope is 0 or vertical");
    const double d = syy - delta * sxx;
    const double b = (d + sqrt(d * d + 4 * delta * sxy * sxy)) / (2 * sxy);   // 二次方程取和 sxy 同号的根
    return {my - b * mx, b};                                     // 直线过 (x̄, ȳ)
}

int main() {                                                     // 测试用：n delta，然后 n 对 x y
    size_t n; double delta; cin >> n >> delta;
    vector<double> x(n), y(n);
    for (size_t i = 0; i < n; ++i) cin >> x[i] >> y[i];
    auto [a, b] = deming(x, y, delta);
    printf("%.12g %.12g\n", a, b);
}
