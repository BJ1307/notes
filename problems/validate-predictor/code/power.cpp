// 第 25 题：从一个 T×N 的信号和收益面板，算每天的 IC，再算 t 值、Newey-West t 值和需要的天数（C++ 版，和 power.py 一致）。
// 输入：T N L，然后 T×N 的信号（按行），然后 T×N 的收益（已和信号对齐：signal[t] 预测 ret[t]）。L 是 Newey-West 的滞后阶数。
// 输出一行：IC 均值、IC 标准差、t 值、Newey-West t 值、t 达到 1.96 需要的天数、80% 把握 t > 1.96 的天数、80% 把握 t > 3 的天数。
#include <cmath>
#include <cstdio>
#include <vector>
using namespace std;

// 一天的截面相关系数：两列先各自去均值，再算 Σxy / √(Σx²·Σy²)
double corr(const vector<double>& x, const vector<double>& y) {
    int n = (int)x.size();
    double mx = 0, my = 0;
    for (int i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double sxy = 0, sxx = 0, syy = 0;
    for (int i = 0; i < n; ++i) {
        double a = x[i] - mx, b = y[i] - my;
        sxy += a * b; sxx += a * a; syy += b * b;
    }
    return sxy / sqrt(sxx * syy);
}

int main() {
    int T, N, L;
    if (scanf("%d %d %d", &T, &N, &L) != 3) return 1;
    vector<vector<double>> s(T, vector<double>(N)), r(T, vector<double>(N));
    for (auto& row : s) for (auto& v : row) if (scanf("%lf", &v) != 1) return 1;
    for (auto& row : r) for (auto& v : row) if (scanf("%lf", &v) != 1) return 1;

    vector<double> ic(T);
    for (int t = 0; t < T; ++t) ic[t] = corr(s[t], r[t]);    // 每天一个 IC

    double mean = 0;
    for (double v : ic) mean += v;
    mean /= T;
    double ss = 0;
    for (double v : ic) ss += (v - mean) * (v - mean);
    double sd = sqrt(ss / (T - 1));                          // 样本标准差（除以 T − 1）
    double t = mean / (sd / sqrt((double)T));                // 普通 t 值

    double lrv = ss / T;                                     // Newey-West 长期方差：γ0 + 2Σ(1 − k/(L+1))γk
    for (int k = 1; k <= L; ++k) {
        double g = 0;
        for (int i = k; i < T; ++i) g += (ic[i] - mean) * (ic[i - k] - mean);
        lrv += 2.0 * (1.0 - (double)k / (L + 1)) * g / T;
    }
    double t_nw = mean / sqrt(lrv / T);

    const double z80 = 0.8416212335729143;                   // 标准正态的 80% 分位数
    auto days = [&](double c) { double q = c * sd / mean; return q * q; };   // ((门槛)·sd/IC)²
    printf("%.12g %.12g %.12g %.12g %.12g %.12g %.12g\n", mean, sd, t, t_nw, days(1.96), days(1.96 + z80), days(3.0 + z80));
    return 0;
}
