// 第 21 题：用成交量构造 alpha 信号（C++ 版，和 volume_signals.py 逐项一致）。
// 输入（标准输入）：T N，然后 T×N 个日收益，再 T×N 个对数成交量（按天一行）。
// 输出：每天三个信号（异常成交量、高成交量溢价、放量反转）对下一天收益的截面秩相关（rank IC）。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>
using namespace std;

using Mat = vector<vector<double>>;          // Mat[t][i]：第 t 天、第 i 只股票
const double NaN = numeric_limits<double>::quiet_NaN();

// 异常成交量：今天的对数成交量减去过去 window 天（不含今天）的均值，再除以过去的样本标准差
Mat abnormal_volume(const Mat& lv, int window = 20) {
    int T = lv.size(), N = lv[0].size();
    Mat out(T, vector<double>(N, NaN));      // 没有足够历史的前 window 天保持 NaN
    for (int t = window; t < T; ++t)
        for (int i = 0; i < N; ++i) {
            double s = 0, s2 = 0;
            for (int k = t - window; k < t; ++k) s += lv[k][i];     // 过去 window 天的和
            double m = s / window;                                  // 均值
            for (int k = t - window; k < t; ++k) s2 += (lv[k][i] - m) * (lv[k][i] - m);
            double sd = sqrt(s2 / (window - 1));                    // 样本标准差（除以 window-1）
            out[t][i] = (lv[t][i] - m) / sd;
        }
    return out;
}

// 过去 window 天（不含今天）收益的样本标准差
Mat realized_vol(const Mat& r, int window = 20) {
    int T = r.size(), N = r[0].size();
    Mat out(T, vector<double>(N, NaN));
    for (int t = window; t < T; ++t)
        for (int i = 0; i < N; ++i) {
            double s = 0, s2 = 0;
            for (int k = t - window; k < t; ++k) s += r[k][i];
            double m = s / window;
            for (int k = t - window; k < t; ++k) s2 += (r[k][i] - m) * (r[k][i] - m);
            out[t][i] = sqrt(s2 / (window - 1));
        }
    return out;
}

// 一组数的名次（0 起），相同的数取平均名次；和 Python 的 rank() 相同
vector<double> ranks(const vector<double>& v) {
    int n = v.size();
    vector<int> idx(n);
    iota(idx.begin(), idx.end(), 0);                                // idx = 0, 1, ..., n-1
    stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return v[a] < v[b]; });   // 按值从小到大排下标
    vector<double> r(n);
    for (int i = 0; i < n;) {
        int j = i;
        while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) ++j;        // [i, j] 是一段相同的值
        for (int k = i; k <= j; ++k) r[idx[k]] = (i + j) / 2.0;     // 这段都取平均名次
        i = j + 1;
    }
    return r;
}

// 皮尔逊相关系数
double corr(const vector<double>& a, const vector<double>& b) {
    int n = a.size();
    double ma = accumulate(a.begin(), a.end(), 0.0) / n, mb = accumulate(b.begin(), b.end(), 0.0) / n;
    double sab = 0, saa = 0, sbb = 0;
    for (int k = 0; k < n; ++k) {
        sab += (a[k] - ma) * (b[k] - mb);
        saa += (a[k] - ma) * (a[k] - ma);
        sbb += (b[k] - mb) * (b[k] - mb);
    }
    return sab / sqrt(saa * sbb);
}

// 第 t 天的 rank IC：只用信号和未来收益都不是 NaN 的股票；少于 10 只或信号全相同时返回 NaN
double rank_ic_day(const vector<double>& sig, const vector<double>& fwd) {
    vector<double> a, b;
    for (size_t i = 0; i < sig.size(); ++i)
        if (!isnan(sig[i]) && !isnan(fwd[i])) { a.push_back(sig[i]); b.push_back(fwd[i]); }
    if (a.size() < 10) return NaN;
    if (all_of(a.begin(), a.end(), [&](double x) { return x == a[0]; })) return NaN;
    return corr(ranks(a), ranks(b));
}

int main() {
    int T, N;
    if (scanf("%d %d", &T, &N) != 2) return 0;
    Mat r(T, vector<double>(N)), lv(T, vector<double>(N));
    for (auto& row : r) for (auto& x : row) if (scanf("%lf", &x) != 1) return 1;
    for (auto& row : lv) for (auto& x : row) if (scanf("%lf", &x) != 1) return 1;

    Mat av = abnormal_volume(lv), vol = realized_vol(r);
    Mat hvp(T, vector<double>(N, 0.0)), rev(T, vector<double>(N, 0.0));
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < N; ++i) {
            double a = isnan(av[t][i]) ? 0.0 : av[t][i];               // 和 numpy 的 nan_to_num 一样：NaN 当 0
            bool calm = !isnan(vol[t][i]) && fabs(r[t][i]) < vol[t][i]; // 今天的收益小于 1 个标准差
            hvp[t][i] = calm ? a : 0.0;                                 // 高成交量溢价：放量但没怎么动
            rev[t][i] = -r[t][i] * max(a, 0.0);                         // 放量反转：放量的价格变动明天回吐
        }
    // 下一天的收益：fwd[t] = r[t+1]，最后一天没有
    Mat fwd(T, vector<double>(N, NaN));
    for (int t = 0; t + 1 < T; ++t) fwd[t] = r[t + 1];
    for (int t = 0; t < T; ++t)
        printf("%.12g %.12g %.12g\n", rank_ic_day(av[t], fwd[t]), rank_ic_day(hvp[t], fwd[t]), rank_ic_day(rev[t], fwd[t]));
    return 0;
}
