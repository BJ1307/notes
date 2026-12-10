// 第 46 题：滚动"1 年训练、1 个月测试"，目标和预测的标准差。和 rolling.py 同一个模拟市场、同样的计算。
// 输入一行：模式
//   months    原始回归：每个测试月的 起点、目标 std、预测 std、理论最优预测 std、IC、校准斜率
//   variants  几种做法的整体指标：原始 / 波动标准化 / 加岭回归 / 4 年窗口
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
    double normal() {
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53;
        const double u2 = static_cast<double>(next() >> 11) * 0x1.0p-53;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

struct Params {
    int T = 2520, train = 252, test = 21;
    double beta = 0.12, rho_f = 0.9, phi = 0.98, eta = 0.06;
    int c0 = 1300, clen = 60; double cmul = 3.0;
    std::uint64_t seed = 4646;
};

const int K = 5;                                    // 特征个数
struct Market { std::vector<double> sigma, f, y, X; };   // X 按行存：第 t 行第 j 列在 t*K + j

Market make_market(const Params& p) {
    SplitMix64 g(p.seed);
    std::vector<double> z(static_cast<std::size_t>(p.T) * 5);
    for (double& v : z) v = g.normal();             // 第 t 天的 5 个数：波动冲击、信号冲击、收益噪声、两个噪声特征
    Market m{std::vector<double>(p.T), std::vector<double>(p.T), std::vector<double>(p.T, 0.0),
             std::vector<double>(static_cast<std::size_t>(p.T) * K, 0.0)};
    std::vector<double> h(p.T);
    h[0] = z[0] * p.eta / std::sqrt(1 - p.phi * p.phi);
    m.f[0] = z[1];
    for (int t = 1; t < p.T; ++t) {
        h[t] = p.phi * h[t - 1] + p.eta * z[t * 5 + 0];
        m.f[t] = p.rho_f * m.f[t - 1] + std::sqrt(1 - p.rho_f * p.rho_f) * z[t * 5 + 1];
    }
    for (int t = 0; t < p.T; ++t) {
        double bump = 0;                            // 危机：持续 clen 天，再按 40 天的时间常数回落
        if (t >= p.c0) bump = (p.cmul - 1) * std::exp(-std::max(t - p.c0 - p.clen, 0) / 40.0);
        m.sigma[t] = 0.01 * std::exp(h[t]) * (1 + bump);
    }
    for (int t = 1; t < p.T; ++t) m.y[t] = m.sigma[t] * (p.beta * m.f[t - 1] + z[t * 5 + 2]);
    for (int t = 2; t < p.T; ++t) {
        m.X[t * K + 0] = m.f[t - 1];
        m.X[t * K + 1] = m.y[t - 1];
        m.X[t * K + 2] = m.y[t - 2];
        m.X[t * K + 3] = z[t * 5 + 3];
        m.X[t * K + 4] = z[t * 5 + 4];
    }
    return m;
}

std::vector<double> ewma_vol(const std::vector<double>& y, double lam = 0.94) {
    std::vector<double> v(y.size());
    double v2 = 1e-4;
    v[0] = std::sqrt(v2);
    for (std::size_t t = 1; t < y.size(); ++t) { v2 = lam * v2 + (1 - lam) * y[t - 1] * y[t - 1]; v[t] = std::sqrt(v2); }
    return v;
}

// 对称正定方程组：楚列斯基分解
std::vector<double> chol_solve(std::vector<double> M, std::vector<double> v, int n) {
    for (int j = 0; j < n; ++j) {
        double d = M[j * n + j];
        for (int k = 0; k < j; ++k) d -= M[j * n + k] * M[j * n + k];
        M[j * n + j] = std::sqrt(d);
        for (int i = j + 1; i < n; ++i) {
            double s = M[i * n + j];
            for (int k = 0; k < j; ++k) s -= M[i * n + k] * M[j * n + k];
            M[i * n + j] = s / M[j * n + j];
        }
    }
    for (int i = 0; i < n; ++i) { for (int k = 0; k < i; ++k) v[i] -= M[i * n + k] * v[k]; v[i] /= M[i * n + i]; }
    for (int i = n - 1; i >= 0; --i) { for (int k = i + 1; k < n; ++k) v[i] -= M[k * n + i] * v[k]; v[i] /= M[i * n + i]; }
    return v;
}

// 带截距的线性回归：特征在训练集上标准化，ridge > 0 时只惩罚非截距系数。返回测试集上的预测。
std::vector<double> fit_predict(const std::vector<double>& Xtr, const std::vector<double>& ytr,
                                const std::vector<double>& Xte, double ridge) {
    const int n = static_cast<int>(ytr.size()), m = static_cast<int>(Xte.size() / K), D = K + 1;
    std::vector<double> mu(K, 0.0), sd(K, 0.0);
    for (int i = 0; i < n; ++i) for (int j = 0; j < K; ++j) mu[j] += Xtr[i * K + j];
    for (int j = 0; j < K; ++j) mu[j] /= n;
    for (int i = 0; i < n; ++i) for (int j = 0; j < K; ++j) sd[j] += (Xtr[i * K + j] - mu[j]) * (Xtr[i * K + j] - mu[j]);
    for (int j = 0; j < K; ++j) sd[j] = std::sqrt(sd[j] / n);        // 和 numpy 的 std 一样除以 n
    std::vector<double> M(D * D, 0.0), v(D, 0.0), row(D);
    for (int i = 0; i < n; ++i) {
        row[0] = 1.0;
        for (int j = 0; j < K; ++j) row[j + 1] = (Xtr[i * K + j] - mu[j]) / sd[j];
        for (int a = 0; a < D; ++a) { v[a] += row[a] * ytr[i]; for (int b = 0; b < D; ++b) M[a * D + b] += row[a] * row[b]; }
    }
    for (int a = 1; a < D; ++a) M[a * D + a] += ridge * n;
    std::vector<double> w = chol_solve(M, v, D), pred(m);
    for (int i = 0; i < m; ++i) {
        double s = w[0];
        for (int j = 0; j < K; ++j) s += w[j + 1] * (Xte[i * K + j] - mu[j]) / sd[j];
        pred[i] = s;
    }
    return pred;
}

double mean(const std::vector<double>& x) { double s = 0; for (double v : x) s += v; return s / x.size(); }
double cov(const std::vector<double>& a, const std::vector<double>& b) {   // 样本协方差（除以 n−1）
    const double ma = mean(a), mb = mean(b); double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) s += (a[i] - ma) * (b[i] - mb);
    return s / (a.size() - 1);
}

struct Run { std::vector<std::vector<double>> months; std::vector<double> ys, ps; };

Run rolling(const Params& p, bool volnorm, double ridge) {
    Market m = make_market(p);
    std::vector<double> v = ewma_vol(m.y);
    Run r;
    for (int s = std::max(300, p.train); s + p.test <= p.T; s += p.test) {
        std::vector<double> Xtr, ytr, Xte;
        for (int t = s - p.train; t < s; ++t) {
            for (int j = 0; j < K; ++j) Xtr.push_back(m.X[t * K + j] / ((volnorm && (j == 1 || j == 2)) ? v[t] : 1.0));
            ytr.push_back(volnorm ? m.y[t] / v[t] : m.y[t]);
        }
        for (int t = s; t < s + p.test; ++t)
            for (int j = 0; j < K; ++j) Xte.push_back(m.X[t * K + j] / ((volnorm && (j == 1 || j == 2)) ? v[t] : 1.0));
        std::vector<double> pred = fit_predict(Xtr, ytr, Xte, ridge);
        std::vector<double> yt(m.y.begin() + s, m.y.begin() + s + p.test), oracle(p.test);
        for (int i = 0; i < p.test; ++i) {
            if (volnorm) pred[i] *= v[s + i];                              // 乘回当时的波动
            oracle[i] = m.sigma[s + i] * p.beta * m.f[s + i - 1];
        }
        const double vy = cov(yt, yt), vp = cov(pred, pred), c = cov(yt, pred);
        r.months.push_back({static_cast<double>(s), std::sqrt(vy), std::sqrt(vp), std::sqrt(cov(oracle, oracle)),
                            c / std::sqrt(vy * vp), c / vp});
        r.ys.insert(r.ys.end(), yt.begin(), yt.end());
        r.ps.insert(r.ps.end(), pred.begin(), pred.end());
    }
    return r;
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "months") {
        Run r = rolling(Params{}, false, 0.0);
        for (auto& row : r.months)
            std::printf("start %d std_y %.6f std_pred %.6f std_oracle %.6f ic %+.4f slope %+.4f\n",
                        static_cast<int>(row[0]), row[1], row[2], row[3], row[4], row[5]);
    } else if (mode == "variants") {
        struct V { const char* name; int train; bool vn; double ridge; };
        for (V v : {V{"raw_1y", 252, false, 0.0}, V{"volnorm_1y", 252, true, 0.0}, V{"volnorm_ridge_1y", 252, true, 2.0},
                    V{"volnorm_4y", 1008, true, 0.0}, V{"volnorm_ridge_4y", 1008, true, 2.0}}) {
            Params p; p.train = v.train;
            Run r = rolling(p, v.vn, v.ridge);
            const double vy = cov(r.ys, r.ys), vp = cov(r.ps, r.ps), c = cov(r.ys, r.ps);
            double sse = 0, sst = 0; const double my = mean(r.ys);
            for (std::size_t i = 0; i < r.ys.size(); ++i) { sse += (r.ys[i] - r.ps[i]) * (r.ys[i] - r.ps[i]); sst += (r.ys[i] - my) * (r.ys[i] - my); }
            std::printf("%-17s ic %+.4f slope %+.4f oos_r2 %+.5f ratio %.4f\n", v.name, c / std::sqrt(vy * vp), c / vp,
                        1 - sse / sst, std::sqrt(vp / vy));
        }
    }
    return 0;
}
