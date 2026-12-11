// 第 85 题：快特征（每秒）和慢特征（每天）——模拟、各周期的 IC、各自在自己的频率上估计参数（C++17，只用标准库）。
// 和 Python 用同样的随机数（splitmix64 + Box–Muller），结果一致。
// 用法（stdin）：SEED DAYS H1 H2 ...    例如 "1 250 1 10 60 300 1000"
// 输出：每个周期 h 的快 IC、慢 IC；用前 200 天估计的 β_f、φ、κ_s；以及第 0 天前 5 秒按周期 60 叠加的预测
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

constexpr int T = 2000;                                   // 一天多少秒
constexpr double KAPPA_S = 4.5, KAPPA_U = 15.0, BETA_F = 0.05, PHI = 0.9;

std::vector<double> normals(uint64_t seed, size_t n) {    // splitmix64 + Box–Muller
    std::vector<double> out(n);
    uint64_t s = seed;
    auto next = [&s]() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    const double pi = std::acos(-1.0);
    for (auto& v : out) {
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * std::ldexp(1.0, -53);
        const double u2 = static_cast<double>(next() >> 11) * std::ldexp(1.0, -53);
        v = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * pi * u2);
    }
    return out;
}

struct Sim {
    int days;
    std::vector<double> S, U, F, r;                       // S、U 每天一个；F、r 每秒一个
};

Sim simulate(uint64_t seed, int days) {
    const size_t n = static_cast<size_t>(days) * T;
    const auto z = normals(seed, 2 * static_cast<size_t>(days) + 2 * n);
    Sim s{days, {}, {}, std::vector<double>(n), std::vector<double>(n)};
    s.S.assign(z.begin(), z.begin() + days);
    s.U.assign(z.begin() + days, z.begin() + 2 * days);
    const double* e = z.data() + 2 * days;                // 快特征的创新
    const double* eps = e + n;                            // 每秒的噪声
    const double a = std::sqrt(1 - PHI * PHI);
    s.F[0] = e[0];
    for (size_t t = 1; t < n; ++t) s.F[t] = PHI * s.F[t - 1] + a * e[t];   // AR(1)
    for (size_t t = 0; t < n; ++t) {
        const size_t d = t / T;                           // 这一秒属于第几天
        s.r[t] = (KAPPA_S * s.S[d] + KAPPA_U * s.U[d]) / T + eps[t];
        if (t > 0) s.r[t] += BETA_F * s.F[t - 1];         // 上一秒的快特征影响这一秒
    }
    return s;
}

double corr(const std::vector<double>& x, const std::vector<double>& y) {
    const double n = static_cast<double>(x.size());
    double mx = 0, my = 0;
    for (size_t i = 0; i < x.size(); ++i) { mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double sxy = 0, sxx = 0, syy = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        sxy += (x[i] - mx) * (y[i] - my);
        sxx += (x[i] - mx) * (x[i] - mx);
        syy += (y[i] - my) * (y[i] - my);
    }
    return sxy / std::sqrt(sxx * syy);
}

void ic_at(const Sim& s, int h) {
    const size_t n = s.r.size();
    std::vector<double> c(n + 1, 0.0);                    // 前缀和：c[k] = r[0] + … + r[k−1]
    for (size_t t = 0; t < n; ++t) c[t + 1] = c[t] + s.r[t];
    const int stride = std::max(1, h / 10);
    std::vector<double> f, sl, R;
    long valid = 0;
    for (size_t t = 0; t + h < n; ++t) {
        if (static_cast<int>(t % T) + h >= T) continue;   // 跨天的不要
        if (valid++ % stride) continue;                   // 每 stride 个合法样本取一个
        f.push_back(s.F[t]);
        sl.push_back(s.S[t / T]);
        R.push_back(c[t + h + 1] - c[t + 1]);             // 往后 h 秒的收益
    }
    std::printf("h %d ic_fast %.10f ic_slow %.10f n %zu\n", h, corr(f, R), corr(sl, R), R.size());
}

int main() {
    uint64_t seed;
    int days;
    std::cin >> seed >> days;
    const Sim s = simulate(seed, days);
    for (int h; std::cin >> h;) ic_at(s, h);
    // 各自在自己的频率上估计（前 200 天）
    const int train = std::min(200, days);
    const size_t n = static_cast<size_t>(train) * T;
    std::vector<double> x(s.F.begin(), s.F.begin() + static_cast<long>(n) - 1), y(s.r.begin() + 1, s.r.begin() + static_cast<long>(n));
    std::vector<double> f1(s.F.begin() + 1, s.F.begin() + static_cast<long>(n));
    auto slope = [](const std::vector<double>& xs, const std::vector<double>& ys) {   // 一元回归的斜率
        double mx = 0, my = 0;
        for (size_t i = 0; i < xs.size(); ++i) { mx += xs[i]; my += ys[i]; }
        mx /= static_cast<double>(xs.size()); my /= static_cast<double>(xs.size());
        double sxy = 0, sxx = 0;
        for (size_t i = 0; i < xs.size(); ++i) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) * (xs[i] - mx); }
        return sxy / sxx;
    };
    const double beta_f = slope(x, y), phi = slope(x, f1);
    std::vector<double> daily(static_cast<size_t>(train), 0.0), sd(s.S.begin(), s.S.begin() + train);
    for (size_t t = 0; t < n; ++t) daily[t / T] += s.r[t];          // 每天的总收益
    const double kappa_s = slope(sd, daily);
    std::printf("beta_f %.10f phi %.10f kappa_s %.10f\n", beta_f, phi, kappa_s);
    const int h = 60;                                     // 决策周期 60 秒：两个分量叠加
    for (int t = 0; t < 5; ++t) {
        const double pred = beta_f * s.F[static_cast<size_t>(t)] * (1 - std::pow(phi, h)) / (1 - phi) + kappa_s * s.S[0] * h / T;
        std::printf("t %d forecast60 %.10f\n", t, pred);
    }
    return 0;
}
