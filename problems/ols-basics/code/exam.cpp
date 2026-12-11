// 考场版：一元 OLS。两遍算法（先求均值再求离差积）比“平方和公式”数值稳定。
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>
using namespace std;

pair<double, double> ols1(const vector<double>& x, const vector<double>& y) {   // 返回 (截距 a, 斜率 b)
    const size_t n = x.size();
    if (n < 2 || y.size() != n) throw invalid_argument("need n >= 2 points of equal length");
    double mx = 0, my = 0;
    for (size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double sxy = 0, sxx = 0;
    for (size_t i = 0; i < n; ++i) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) * (x[i] - mx); }
    if (sxx == 0) throw invalid_argument("x is constant: slope undefined");
    const double b = sxy / sxx;
    return {my - b * mx, b};
}

int main() {                                   // 测试用：n，然后 n 对 x y
    size_t n; cin >> n;
    vector<double> x(n), y(n);
    for (size_t i = 0; i < n; ++i) cin >> x[i] >> y[i];
    auto [a, b] = ols1(x, y);
    printf("%.12g %.12g\n", a, b);
}
