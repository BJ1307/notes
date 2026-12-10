// 第 54 题：OLS 假设被违反时的蒙特卡洛。和 olsassume.py 用同一串随机数、同样的场景，结果逐位对得上（只差浮点舍入）。
// 输入一行：sim REPS
// 每个场景输出一行：名字 平均估计 偏差 估计的真实标准差 普通标准误均值 稳健标准误均值 普通区间覆盖率 稳健区间覆盖率
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

const double PI = std::acos(-1.0);

struct SplitMix64 {
    std::uint64_t s;
    explicit SplitMix64(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53; }   // (0, 1]
    double normal() {                                                                   // Box–Muller，一次用两个
        const double u1 = uniform();
        const double u2 = static_cast<double>(next() >> 11) * 0x1.0p-53;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

using Mat = std::vector<std::vector<double>>;

// Gauss–Jordan 求 k×k 矩阵的逆（k ≤ 3，XᵀX 正定，不需要选主元也稳定，但这里仍按列选最大主元）
Mat inverse(Mat a) {
    const int k = static_cast<int>(a.size());
    Mat inv(k, std::vector<double>(k, 0.0));
    for (int i = 0; i < k; ++i) inv[i][i] = 1.0;
    for (int c = 0; c < k; ++c) {
        int p = c;
        for (int r = c + 1; r < k; ++r) if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
        std::swap(a[c], a[p]); std::swap(inv[c], inv[p]);
        const double d = a[c][c];
        for (int j = 0; j < k; ++j) { a[c][j] /= d; inv[c][j] /= d; }
        for (int r = 0; r < k; ++r) {
            if (r == c) continue;
            const double f = a[r][c];
            for (int j = 0; j < k; ++j) { a[r][j] -= f * a[c][j]; inv[r][j] -= f * inv[c][j]; }
        }
    }
    return inv;
}

struct Fit { std::vector<double> b; double var_cls, var_white, var_nw; };

// 一次回归。X: n 行 k 列（第 0 列是常数 1），y: n。只返回第 j 个系数的三种方差。
Fit ols(const Mat& X, const std::vector<double>& y, int j, int nw_lag) {
    const int n = static_cast<int>(X.size()), k = static_cast<int>(X[0].size());
    Mat xtx(k, std::vector<double>(k, 0.0));
    std::vector<double> xty(k, 0.0);
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < k; ++a) {
            xty[a] += X[i][a] * y[i];
            for (int c = 0; c < k; ++c) xtx[a][c] += X[i][a] * X[i][c];
        }
    const Mat inv = inverse(xtx);
    Fit f;
    f.b.assign(k, 0.0);
    for (int a = 0; a < k; ++a) for (int c = 0; c < k; ++c) f.b[a] += inv[a][c] * xty[c];
    std::vector<double> e(n);
    double sse = 0;
    for (int i = 0; i < n; ++i) {
        double fit = 0;
        for (int a = 0; a < k; ++a) fit += X[i][a] * f.b[a];
        e[i] = y[i] - fit;
        sse += e[i] * e[i];
    }
    f.var_cls = sse / (n - k) * inv[j][j];
    // 夹心估计：inv · meat · inv，只要第 j 个对角元：Σ_ab inv[j][a]·meat[a][b]·inv[b][j]
    Mat meat(k, std::vector<double>(k, 0.0));
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < k; ++a)
            for (int c = 0; c < k; ++c) meat[a][c] += X[i][a] * e[i] * X[i][c] * e[i];
    auto sandwich = [&](const Mat& m) {
        double v = 0;
        for (int a = 0; a < k; ++a) for (int c = 0; c < k; ++c) v += inv[j][a] * m[a][c] * inv[c][j];
        return v;
    };
    f.var_white = sandwich(meat);
    for (int l = 1; l <= nw_lag; ++l) {
        const double w = 1.0 - static_cast<double>(l) / (nw_lag + 1);
        for (int t = l; t < n; ++t)
            for (int a = 0; a < k; ++a)
                for (int c = 0; c < k; ++c)
                    meat[a][c] += w * (X[t][a] * e[t] * X[t - l][c] * e[t - l] + X[t - l][a] * e[t - l] * X[t][c] * e[t]);
    }
    f.var_nw = sandwich(meat);
    return f;
}

// 平稳 AR(1)：输入新息（已乘好标准差），x_0 = e_0/√(1−φ²)，x_t = φ x_{t−1} + e_t
std::vector<double> ar1(const std::vector<double>& e, double phi) {
    std::vector<double> x(e.size());
    x[0] = e[0] / std::sqrt(1 - phi * phi);
    for (std::size_t t = 1; t < e.size(); ++t) x[t] = phi * x[t - 1] + e[t];
    return x;
}

struct Sample { Mat X; std::vector<double> y; };

// 第 rep 份数据。g / g2 是这个场景的随机数发生器，按 Python 里 reshape(reps, n, m) 的顺序取数
Sample draw(const std::string& name, SplitMix64& g, SplitMix64& g2) {
    Sample s;
    auto rows = [](int n, int m, SplitMix64& gen) {                       // n 行 m 列标准正态
        Mat z(n, std::vector<double>(m));
        for (int i = 0; i < n; ++i) for (int c = 0; c < m; ++c) z[i][c] = gen.normal();
        return z;
    };
    if (name == "baseline" || name == "hetero" || name == "small_norm" || name == "nonlinear") {
        const int n = (name == "small_norm") ? 10 : 100;
        const Mat z = rows(n, 2, g);
        for (int i = 0; i < n; ++i) {
            const double x = z[i][0];
            double y;
            if (name == "hetero") y = 1 + 2 * x + z[i][1] * (0.3 + 1.2 * std::fabs(x));
            else if (name == "nonlinear") y = std::exp(x) + 0.5 * z[i][1];
            else y = 1 + 2 * x + z[i][1];
            s.X.push_back({1.0, x}); s.y.push_back(y);
        }
    } else if (name == "autocorr") {
        const int n = 100;
        const Mat z = rows(n, 2, g);
        std::vector<double> ex(n), ee(n);
        const double sc = std::sqrt(1 - 0.8 * 0.8);
        for (int i = 0; i < n; ++i) { ex[i] = z[i][0] * sc; ee[i] = z[i][1] * sc; }
        const auto x = ar1(ex, 0.8), eps = ar1(ee, 0.8);
        for (int i = 0; i < n; ++i) { s.X.push_back({1.0, x[i]}); s.y.push_back(1 + 2 * x[i] + eps[i]); }
    } else if (name == "omitted" || name == "measure" || name == "collinear") {
        const int n = 100;
        const Mat z = rows(n, 3, g);
        for (int i = 0; i < n; ++i) {
            const double x = z[i][0];
            if (name == "omitted") {
                const double w = 0.6 * x + 0.8 * z[i][1];
                s.X.push_back({1.0, x}); s.y.push_back(1 + 2 * x + 1.5 * w + z[i][2]);
            } else if (name == "measure") {
                s.X.push_back({1.0, x + 0.5 * z[i][2]}); s.y.push_back(1 + 2 * x + z[i][1]);
            } else {
                const double x2 = 0.98 * x + std::sqrt(1 - 0.98 * 0.98) * z[i][1];
                s.X.push_back({1.0, x, x2}); s.y.push_back(1 + 2 * x + x2 + z[i][2]);
            }
        }
    } else if (name == "small_skew") {
        const int n = 10;
        for (int i = 0; i < n; ++i) s.X.push_back({1.0, g.normal()});
        for (int i = 0; i < n; ++i) s.y.push_back(1 + 2 * s.X[i][1] + (-std::log(g2.uniform()) - 1.0));
    } else if (name == "stambaugh") {
        const int n = 60;
        const Mat z = rows(n + 1, 2, g);
        std::vector<double> v(n + 1), u(n + 1);
        for (int i = 0; i <= n; ++i) { v[i] = z[i][0] * std::sqrt(1 - 0.95 * 0.95); u[i] = -0.9 * z[i][0] + std::sqrt(1 - 0.81) * z[i][1]; }
        const auto x = ar1(v, 0.95);
        for (int i = 0; i < n; ++i) { s.X.push_back({1.0, x[i]}); s.y.push_back(u[i + 1]); }
    }
    return s;
}

int main() {
    std::string mode;
    int reps;
    std::cin >> mode >> reps;
    struct Sc { const char* name; std::uint64_t seed; double truth; bool nw; };
    const Sc scs[] = {{"baseline", 101, 2.0, false}, {"hetero", 102, 2.0, false}, {"autocorr", 103, 2.0, true},
                      {"omitted", 104, 2.0, false}, {"measure", 105, 2.0, false}, {"collinear", 106, 2.0, false},
                      {"small_norm", 107, 2.0, false}, {"small_skew", 108, 2.0, false},
                      {"nonlinear", 110, std::exp(0.5), false}, {"stambaugh", 111, 0.0, false}};
    for (const auto& sc : scs) {
        SplitMix64 g(sc.seed), g2(sc.seed + 1);
        double sum = 0, sum2 = 0, se_c_sum = 0, se_r_sum = 0;
        int cov_c = 0, cov_r = 0;
        for (int r = 0; r < reps; ++r) {
            const Sample s = draw(sc.name, g, g2);
            const int n = static_cast<int>(s.X.size()), k = static_cast<int>(s.X[0].size());
            // t 分布 97.5% 分位数，自由度 n − k（和 Python 里的 T975 相同）
            const double crit = (n - k == 98) ? 1.9844674545084815 : (n - k == 97) ? 1.9847231860139845
                              : (n - k == 8) ? 2.306004135204166 : 2.0017174841452356;
            const Fit f = ols(s.X, s.y, 1, sc.nw ? 8 : 0);
            const double b = f.b[1], se_c = std::sqrt(f.var_cls), se_r = std::sqrt(sc.nw ? f.var_nw : f.var_white);
            sum += b; sum2 += b * b; se_c_sum += se_c; se_r_sum += se_r;
            cov_c += std::fabs(b - sc.truth) <= crit * se_c;
            cov_r += std::fabs(b - sc.truth) <= crit * se_r;
        }
        const double mean = sum / reps, sd = std::sqrt((sum2 - reps * mean * mean) / (reps - 1));
        std::printf("%s %.10f %.10f %.10f %.10f %.10f %.6f %.6f\n", sc.name, mean, mean - sc.truth, sd,
                    se_c_sum / reps, se_r_sum / reps, static_cast<double>(cov_c) / reps, static_cast<double>(cov_r) / reps);
    }
    return 0;
}
