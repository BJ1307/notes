// 第 60 题：500ms 行情延迟的四个模拟（C++17，只用标准库），和 Python 版逐位相同的随机数。
// 用法（stdin 一行）：
//   alpha TAU D N SEED            信号寿命 TAU 格、延迟 D 格，还剩多少 alpha（模拟 和 理论 φ^D）
//   stale N SIGMA H D SEED        按 D 格前的价格挂单，被挑走的比例和每格平均亏损
//   xcorr N DELAY JITTER SEED L   用收益率互相关估计延迟，输出最佳滞后和几个滞后上的相关系数
//   nowcast N RHO D SEED          用实时的相关品种 B 补全慢行情 A，输出两种估计的误差方差
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;

// splitmix64：第 i 个数 = 搅拌(seed + i·GOLDEN)，和 numpy 的向量化写法完全一样
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// n 个标准正态数：每两个均匀数做一次 Box–Muller
Vec normals(uint64_t seed, size_t n) {
    SplitMix64 g(seed);
    const double two53 = std::ldexp(1.0, -53), PI = 3.14159265358979323846;
    Vec z(n);
    for (size_t i = 0; i < n; ++i) {
        const double u1 = (static_cast<double>(g.next() >> 11) + 1.0) * two53;   // (0, 1]
        const double u2 = static_cast<double>(g.next() >> 11) * two53;           // [0, 1)
        z[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
    return z;
}

// 平稳 AR(1)：s₀ = e₀，s_t = φ s_{t−1} + √(1−φ²) e_t
Vec ar1(const Vec& e, double phi) {
    Vec s(e.size());
    s[0] = e[0];
    const double c = std::sqrt(1.0 - phi * phi);
    for (size_t t = 1; t < e.size(); ++t) s[t] = phi * s[t - 1] + c * e[t];
    return s;
}

Vec cumsum(const Vec& v, double scale) {
    Vec c(v.size());
    double acc = 0.0;
    for (size_t i = 0; i < v.size(); ++i) c[i] = (acc += scale * v[i]);
    return c;
}

// 两个等长序列的皮尔逊相关系数
double corr(const double* a, const double* b, size_t n) {
    double ma = 0, mb = 0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= static_cast<double>(n); mb /= static_cast<double>(n);
    double sab = 0, saa = 0, sbb = 0;
    for (size_t i = 0; i < n; ++i) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return sab / std::sqrt(saa * sbb);
}

double variance(const Vec& v) {
    double m = 0;
    for (double x : v) m += x;
    m /= static_cast<double>(v.size());
    double s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return s / static_cast<double>(v.size());
}

void run_alpha(double tau, size_t d, size_t n, uint64_t seed) {
    const double phi = std::exp(-1.0 / tau), a = 0.2;
    const Vec z = normals(seed, 2 * n);
    const Vec s = ar1(Vec(z.begin(), z.begin() + static_cast<long>(n)), phi);
    Vec r(n, 0.0);
    for (size_t t = 1; t < n; ++t) r[t] = a * s[t - 1] + z[n + t];   // t−1 到 t 的收益
    double pnl0 = 0, pnld = 0;
    for (size_t t = d; t + 1 < n; ++t) {
        pnl0 += s[t] * r[t + 1];          // 没有延迟：t 时刻持仓 s_t
        pnld += s[t - d] * r[t + 1];      // 有延迟：t 时刻只知道 s_{t−d}
    }
    std::printf("alpha sim %.4f theory %.4f\n", pnld / pnl0, std::pow(phi, static_cast<double>(d)));
}

void run_stale(size_t n, double sigma, double h, size_t d, uint64_t seed) {
    const Vec m = cumsum(normals(seed, n), sigma);
    size_t picked = 0;
    double loss = 0;
    for (size_t t = d; t < n; ++t) {
        const double move = std::fabs(m[t] - m[t - d]);   // 报价落后了多少
        if (move > h) { ++picked; loss += move - h; }      // 被实时的人挑走，亏 move − h
    }
    const double cnt = static_cast<double>(n - d);
    std::printf("stale picked %.6f loss %.6f\n", static_cast<double>(picked) / cnt, loss / cnt);
}

void run_xcorr(size_t n, int delay, double jitter, uint64_t seed, size_t L) {
    const Vec x = cumsum(normals(seed, n), 1.0);
    const Vec w = ar1(normals(seed + 1, n), 0.999);
    const Vec e = normals(seed + 2, n);
    Vec y(n);
    long last = 0;
    for (size_t t = 0; t < n; ++t) {
        const long dt = delay + static_cast<long>(std::nearbyint(w[t] * jitter));   // 和 np.rint 一样四舍六入五成双
        long idx = std::clamp(static_cast<long>(t) - dt, 0L, static_cast<long>(n) - 1);
        last = std::max(last, idx);                       // 按顺序到达：看到的下标不倒退
        y[t] = x[static_cast<size_t>(last)] + 0.2 * e[t];
    }
    Vec fr(n - 1), sr(n - 1);
    for (size_t t = 0; t + 1 < n; ++t) { fr[t] = x[t + 1] - x[t]; sr[t] = y[t + 1] - y[t]; }
    Vec c(L + 1);
    for (size_t k = 0; k <= L; ++k) c[k] = corr(fr.data(), sr.data() + k, n - 1 - k);   // corr(Δx_{t−k}, Δy_t)
    const size_t best = static_cast<size_t>(std::max_element(c.begin(), c.end()) - c.begin());
    std::printf("xcorr best %zu", best);
    for (size_t k : {size_t(0), size_t(40), size_t(45), size_t(50), size_t(55), size_t(60)})
        if (k <= L) std::printf(" c%zu=%.4f", k, c[k]);
    std::printf("\n");
}

void run_nowcast(size_t n, double rho, size_t d, uint64_t seed) {
    const Vec z = normals(seed, 2 * n);
    Vec ra(n), rb(n);
    for (size_t i = 0; i < n; ++i) {
        ra[i] = z[i];
        rb[i] = rho * z[i] + std::sqrt(1 - rho * rho) * z[n + i];   // B 和 A 的收益相关 ρ
    }
    const Vec A = cumsum(ra, 1.0), B = cumsum(rb, 1.0);
    Vec naive(n - d), fixed(n - d);
    for (size_t t = d; t < n; ++t) {
        naive[t - d] = A[t] - A[t - d];                           // 只用慢的 A：误差 = 这 d 格里 A 的变动
        fixed[t - d] = naive[t - d] - rho * (B[t] - B[t - d]);    // 用实时的 B 补上能预测的部分
    }
    std::printf("nowcast naive %.4f fixed %.4f\n", variance(naive), variance(fixed));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "alpha") {
        double tau; size_t d, n; uint64_t seed;
        std::cin >> tau >> d >> n >> seed;
        run_alpha(tau, d, n, seed);
    } else if (mode == "stale") {
        size_t n, d; double sigma, h; uint64_t seed;
        std::cin >> n >> sigma >> h >> d >> seed;
        run_stale(n, sigma, h, d, seed);
    } else if (mode == "xcorr") {
        size_t n, L; int delay; double jitter; uint64_t seed;
        std::cin >> n >> delay >> jitter >> seed >> L;
        run_xcorr(n, delay, jitter, seed, L);
    } else if (mode == "nowcast") {
        size_t n, d; double rho; uint64_t seed;
        std::cin >> n >> rho >> d >> seed;
        run_nowcast(n, rho, d, seed);
    }
    return 0;
}
