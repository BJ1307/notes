// 第 24 题：同一组预测，同时算 R²、IC、市场中性组合的 Sharpe（含交易成本）和换手（C++ 版，和 r2_profit.py 一致）。
// 输入（标准输入）：T N cost，然后 T×N 个预测值，再 T×N 个实际收益（按天一行）。
// 输出：R²  平均日 IC  不含成本的 Sharpe  含成本的 Sharpe  平均日换手
#include <cmath>
#include <cstdio>
#include <vector>
using namespace std;
using Mat = vector<vector<double>>;

// R² = 1 − Σ(y − p)² / Σ y²：基准是"永远预测 0"
double r2(const Mat& p, const Mat& y) {
    double sse = 0, sst = 0;
    for (size_t t = 0; t < y.size(); ++t)
        for (size_t i = 0; i < y[t].size(); ++i) {
            sse += (y[t][i] - p[t][i]) * (y[t][i] - p[t][i]);
            sst += y[t][i] * y[t][i];
        }
    return 1.0 - sse / sst;
}

// 一天的皮尔逊相关；预测全相同时返回 NaN（这一天不计入平均）
double corr(const vector<double>& a, const vector<double>& b) {
    int n = a.size();
    double ma = 0, mb = 0;
    for (int i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double sab = 0, saa = 0, sbb = 0;
    for (int i = 0; i < n; ++i) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return saa > 0 ? sab / sqrt(saa * sbb) : NAN;
}

double mean_ic(const Mat& p, const Mat& y) {
    double s = 0;
    int k = 0;
    for (size_t t = 0; t < y.size(); ++t) {
        double c = corr(p[t], y[t]);
        if (!isnan(c)) { s += c; ++k; }
    }
    return k ? s / k : 0.0;
}

// 市场中性、总仓位 1 的权重：预测减去当天的截面均值，再除以绝对值之和；当天预测全相同则不下注
Mat weights(const Mat& p) {
    Mat w(p.size(), vector<double>(p[0].size(), 0.0));
    for (size_t t = 0; t < p.size(); ++t) {
        double lo = p[t][0], hi = p[t][0], m = 0;
        for (double x : p[t]) { lo = fmin(lo, x); hi = fmax(hi, x); m += x; }
        if (hi == lo) continue;                                     // 没有截面信息
        m /= p[t].size();
        double gross = 0;
        for (double x : p[t]) gross += fabs(x - m);
        for (size_t i = 0; i < p[t].size(); ++i) w[t][i] = (p[t][i] - m) / gross;
    }
    return w;
}

double sharpe(const vector<double>& pnl) {
    double m = 0, s = 0;
    for (double x : pnl) m += x;
    m /= pnl.size();
    for (double x : pnl) s += (x - m) * (x - m);
    s = sqrt(s / (pnl.size() - 1));                                 // 样本标准差
    return s > 0 ? m / s * sqrt(252.0) : 0.0;
}

int main() {
    int T, N;
    double cost;
    if (scanf("%d %d %lf", &T, &N, &cost) != 3) return 0;
    Mat p(T, vector<double>(N)), y(T, vector<double>(N));
    for (auto& row : p) for (auto& x : row) if (scanf("%lf", &x) != 1) return 1;
    for (auto& row : y) for (auto& x : row) if (scanf("%lf", &x) != 1) return 1;
    Mat w = weights(p);
    vector<double> gross_pnl(T), net_pnl(T);
    double turnover_sum = 0;
    for (int t = 0; t < T; ++t) {
        double g = 0, to = 0;
        for (int i = 0; i < N; ++i) {
            g += w[t][i] * y[t][i];                                 // 当天盈亏
            to += fabs(w[t][i] - (t ? w[t - 1][i] : 0.0));          // 当天换手：第一天从空仓开始
        }
        gross_pnl[t] = g;
        net_pnl[t] = g - cost * to;
        turnover_sum += to;
    }
    printf("%.12g %.12g %.12g %.12g %.12g\n", r2(p, y), mean_ic(p, y), sharpe(gross_pnl), sharpe(net_pnl), turnover_sum / T);
    return 0;
}
