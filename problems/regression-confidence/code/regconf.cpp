// 第 45 题：回归的 confidence 指标、样本量。和 regconf.py 同一串随机数、同样的模拟。
// 输入一行：模式
//   demo       两组数据：R² 很小 t 很大 / R² 较大 t 较小
//   overlap    重叠多日收益：普通标准误 vs Newey–West vs 模拟出来的真实标准差；β = 0 时的误报率
//   power      r = 0.1 时需要的样本量（公式），以及模拟的检验力
//   learning   p = 10 个特征、真实 R² = 1% 时，样本内/样本外 R² 随 n 的变化
//   window     系数随机游走时，不同窗口长度的估计误差
#include <cmath>      // std::sqrt, std::log, std::cos, std::atanh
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

struct Ols { double b, a, r2, se, se_white, se_nw, t, t_nw; };

// 一元最小二乘 + 三种标准误（见 Python 版的注释）
Ols ols1(const std::vector<double>& x, const std::vector<double>& y, int nw_lag = 0) {
    const std::size_t n = x.size();
    double mx = 0, my = 0;
    for (std::size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double sxx = 0, sxy = 0, sst = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sxx += (x[i] - mx) * (x[i] - mx); sxy += (x[i] - mx) * (y[i] - my); sst += (y[i] - my) * (y[i] - my);
    }
    Ols o{};
    o.b = sxy / sxx;
    o.a = my - o.b * mx;
    std::vector<double> u(n);                                  // u_i = (x_i − x̄)·残差_i
    double sse = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = y[i] - o.a - o.b * x[i];
        sse += e * e;
        u[i] = (x[i] - mx) * e;
    }
    o.r2 = 1 - sse / sst;
    o.se = std::sqrt(sse / (n - 2) / sxx);
    double s = 0;
    for (double v : u) s += v * v;
    o.se_white = std::sqrt(s) / sxx;
    for (int l = 1; l <= nw_lag; ++l) {                        // Bartlett 权重 1 − ℓ/(L+1)
        double c = 0;
        for (std::size_t i = l; i < n; ++i) c += u[i] * u[i - l];
        s += 2 * (1 - static_cast<double>(l) / (nw_lag + 1)) * c;
    }
    o.se_nw = std::sqrt(s) / sxx;
    o.t = o.b / o.se;
    o.t_nw = o.b / o.se_nw;
    return o;
}

// p×p 对称正定方程组 M β = v：楚列斯基分解 M = L Lᵀ，再前代、回代
std::vector<double> chol_solve(std::vector<double> M, std::vector<double> v, int p) {
    for (int j = 0; j < p; ++j) {
        double d = M[j * p + j];
        for (int k = 0; k < j; ++k) d -= M[j * p + k] * M[j * p + k];
        M[j * p + j] = std::sqrt(d);
        for (int i = j + 1; i < p; ++i) {
            double s = M[i * p + j];
            for (int k = 0; k < j; ++k) s -= M[i * p + k] * M[j * p + k];
            M[i * p + j] = s / M[j * p + j];
        }
    }
    for (int i = 0; i < p; ++i) {                              // L z = v
        for (int k = 0; k < i; ++k) v[i] -= M[i * p + k] * v[k];
        v[i] /= M[i * p + i];
    }
    for (int i = p - 1; i >= 0; --i) {                         // Lᵀ β = z
        for (int k = i + 1; k < p; ++k) v[i] -= M[k * p + i] * v[k];
        v[i] /= M[i * p + i];
    }
    return v;
}

int main() {
    std::string mode;
    std::cin >> mode;
    const double Z = 1.959963984540054;
    if (mode == "demo") {
        struct D { std::uint64_t seed; int n; double beta; };
        for (D d : {D{11, 5000, 0.07}, D{14, 20, 0.6}}) {
            SplitMix64 g(d.seed);
            std::vector<double> x(d.n), y(d.n);
            for (int i = 0; i < d.n; ++i) { x[i] = g.normal(); y[i] = d.beta * x[i] + g.normal(); }
            Ols o = ols1(x, y);
            std::printf("n %d b %.6f se %.6f t %.4f r2 %.6f ci %.4f %.4f\n", d.n, o.b, o.se, o.t, o.r2, o.b - Z * o.se, o.b + Z * o.se);
        }
    } else if (mode == "overlap") {
        const int n = 2000, h = 20, sims = 300; const double rho = 0.95, beta = 0.05;
        for (double bt : {beta, 0.0}) {
            std::vector<double> bs; double se = 0, senw = 0, t = 0, tnw = 0; int fp = 0, fpnw = 0;
            for (int s = 0; s < sims; ++s) {
                SplitMix64 g(100 + s);
                std::vector<double> u(n + h), e(n + h), x(n + h), r(n + h, 0.0);
                for (int k = 0; k < n + h; ++k) { u[k] = g.normal(); e[k] = g.normal(); }
                x[0] = u[0];
                for (int k = 1; k < n + h; ++k) x[k] = rho * x[k - 1] + std::sqrt(1 - rho * rho) * u[k];
                for (int k = 1; k < n + h; ++k) r[k] = bt * x[k - 1] + e[k];
                std::vector<double> c(n + h + 1, 0.0);
                for (int k = 0; k < n + h; ++k) c[k + 1] = c[k] + r[k];
                std::vector<double> xs(x.begin(), x.begin() + n), y(n);
                for (int k = 0; k < n; ++k) y[k] = c[k + 1 + h] - c[k + 1];      // 未来 h 天的累计收益
                Ols o = ols1(xs, y, h - 1);
                bs.push_back(o.b); se += o.se; senw += o.se_nw; t += o.t; tnw += o.t_nw;
                fp += std::abs(o.t) > Z; fpnw += std::abs(o.t_nw) > Z;
            }
            double m = 0; for (double b : bs) m += b; m /= sims;
            double v = 0; for (double b : bs) v += (b - m) * (b - m);
            std::printf("beta %.2f true_sd %.6f se %.6f se_nw %.6f t %.4f t_nw %.4f reject %.3f reject_nw %.3f\n",
                        bt, std::sqrt(v / (sims - 1)), se / sims, senw / sims, t / sims, tnw / sims,
                        static_cast<double>(fp) / sims, static_cast<double>(fpnw) / sims);
        }
    } else if (mode == "power") {
        const double r = 0.1, b = r / std::sqrt(1 - r * r);
        const double need = std::pow((Z + 0.8416212335729143) / std::atanh(r), 2) + 3;
        const int n = 783, sims = 2000; int hit = 0;
        for (int s = 0; s < sims; ++s) {
            SplitMix64 g(300 + s);
            std::vector<double> x(n), y(n);
            for (int i = 0; i < n; ++i) { x[i] = g.normal(); y[i] = b * x[i] + g.normal(); }
            hit += std::abs(ols1(x, y).t) > Z;
        }
        std::printf("r %.2f n_needed %.2f power_at_783 %.4f\n", r, need, static_cast<double>(hit) / sims);
    } else if (mode == "learning") {
        const int p = 10, sims = 200; const double r2 = 0.01, b1 = std::sqrt(r2 / (1 - r2)), vy = 1 + b1 * b1;
        for (int n : {50, 100, 300, 1000, 3000, 10000}) {
            double ins = 0, oos = 0;
            for (int s = 0; s < sims; ++s) {
                SplitMix64 g(500ULL + 1000ULL * n + s);
                std::vector<double> X(static_cast<std::size_t>(n) * p), y(n);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < p; ++j) X[i * p + j] = g.normal();
                    y[i] = b1 * X[i * p] + g.normal();              // 只有第一个特征有用
                }
                std::vector<double> M(p * p, 0.0), v(p, 0.0);        // M = XᵀX，v = Xᵀy
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < p; ++j) {
                        v[j] += X[i * p + j] * y[i];
                        for (int k = 0; k < p; ++k) M[j * p + k] += X[i * p + j] * X[i * p + k];
                    }
                std::vector<double> bh = chol_solve(M, v, p);
                double sse = 0, syy = 0;
                for (int i = 0; i < n; ++i) {
                    double f = 0; for (int j = 0; j < p; ++j) f += X[i * p + j] * bh[j];
                    sse += (y[i] - f) * (y[i] - f); syy += y[i] * y[i];
                }
                double d2 = 0;
                for (int j = 0; j < p; ++j) { const double d = bh[j] - (j == 0 ? b1 : 0.0); d2 += d * d; }
                ins += 1 - sse / syy;
                oos += 1 - (1 + d2) / vy;                          // 样本外均方误差 = 1 + ‖β̂ − β‖²
            }
            std::printf("n %d insample %.6f outsample %.6f formula %.6f\n", n, ins / sims, oos / sims,
                        r2 - (1 - r2) * p / (n - p - 1.0));
        }
    } else if (mode == "window") {
        const int T = 20000, sims = 20; const double q = 0.002;
        const int Ls[] = {50, 100, 200, 400, 866, 1500, 3000, 6000};
        const int Lmax = 6000;
        std::vector<double> err(8, 0.0); long long cnt = 0;
        for (int s = 0; s < sims; ++s) {
            SplitMix64 g(700 + s);
            std::vector<double> b(T), x(T), y(T), cxy(T + 1, 0.0), cxx(T + 1, 0.0);
            double beta = 0.1;
            for (int t = 0; t < T; ++t) {
                x[t] = g.normal(); const double e = g.normal(); const double st = g.normal();
                beta += q * st; b[t] = beta;                         // 随机游走的系数
                y[t] = b[t] * x[t] + e;
                cxy[t + 1] = cxy[t] + x[t] * y[t]; cxx[t + 1] = cxx[t] + x[t] * x[t];
            }
            for (int t = Lmax; t < T; ++t, ++cnt)
                for (int k = 0; k < 8; ++k) {
                    const int L = Ls[k];
                    const double bh = (cxy[t] - cxy[t - L]) / (cxx[t] - cxx[t - L]);
                    err[k] += (bh - b[t - 1]) * (bh - b[t - 1]);
                }
        }
        for (int k = 0; k < 8; ++k)
            std::printf("L %d mse %.6f formula %.6f\n", Ls[k], err[k] / cnt, 1.0 / Ls[k] + q * q * Ls[k] / 3);
    }
    return 0;
}
