// 第 73 题：R² 的几个陷阱，C++17 版本（只用标准库），随机数和 Python 版逐位相同。
// 用法（stdin 一行）：
//   noise N K REPS SEED     加 K 个噪声变量：样本内 R²、调整 R²、样本外 R² 的平均
//   spurious N REPS SEED    两条独立随机游走：水平回归和差分回归的平均 R²、|t| > 2 的比例
//   timing RHO N SEED       R² = RHO² 的预测，按预测下注的年化夏普
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;

Vec normals(uint64_t seed, size_t n) {                   // splitmix64 + Box–Muller
    Vec z(n);
    uint64_t s = seed;
    auto next = [&s]() {
        uint64_t x = (s += 0x9E3779B97F4A7C15ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    const double two53 = std::ldexp(1.0, -53), PI = 3.14159265358979323846;
    for (size_t i = 0; i < n; ++i) {
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * two53;
        const double u2 = static_cast<double>(next() >> 11) * two53;
        z[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
    return z;
}

// 带截距的 OLS：X 是 n 行 p 列（行优先），解正规方程（Cholesky）。返回 p+1 个系数
Vec ols(const Vec& X, const Vec& y, size_t n, size_t p) {
    const size_t q = p + 1;
    std::vector<Vec> A(q, Vec(q, 0.0));
    Vec c(q, 0.0), row(q);
    for (size_t i = 0; i < n; ++i) {
        row[0] = 1.0;
        for (size_t j = 0; j < p; ++j) row[j + 1] = X[i * p + j];
        for (size_t a = 0; a < q; ++a) {
            c[a] += row[a] * y[i];
            for (size_t b = 0; b < q; ++b) A[a][b] += row[a] * row[b];
        }
    }
    std::vector<Vec> L(q, Vec(q, 0.0));                   // A = L Lᵀ
    for (size_t j = 0; j < q; ++j) {
        double s = A[j][j];
        for (size_t k = 0; k < j; ++k) s -= L[j][k] * L[j][k];
        L[j][j] = std::sqrt(s);
        for (size_t i = j + 1; i < q; ++i) {
            double t = A[i][j];
            for (size_t k = 0; k < j; ++k) t -= L[i][k] * L[j][k];
            L[i][j] = t / L[j][j];
        }
    }
    Vec z(q), b(q);
    for (size_t i = 0; i < q; ++i) { double s = c[i]; for (size_t k = 0; k < i; ++k) s -= L[i][k] * z[k]; z[i] = s / L[i][i]; }
    for (size_t i = q; i-- > 0;) { double s = z[i]; for (size_t k = i + 1; k < q; ++k) s -= L[k][i] * b[k]; b[i] = s / L[i][i]; }
    return b;
}

double predict(const Vec& b, const Vec& X, size_t i, size_t p) {
    double v = b[0];
    for (size_t j = 0; j < p; ++j) v += b[j + 1] * X[i * p + j];
    return v;
}

void noise(size_t n, size_t k, int reps, uint64_t seed) {
    const size_t p = k + 1, w = k + 2;
    double s_r2 = 0, s_adj = 0, s_oos = 0;
    for (int r = 0; r < reps; ++r) {
        const Vec z = normals(seed + static_cast<uint64_t>(r), 2 * n * w);   // 每行：x、k 个噪声、误差
        Vec Xtr(n * p), Xte(n * p), ytr(n), yte(n);
        for (size_t i = 0; i < 2 * n; ++i) {
            const double* row = &z[i * w];
            const double yy = 0.3 * row[0] + row[k + 1];
            Vec& X = i < n ? Xtr : Xte;
            const size_t ii = i < n ? i : i - n;
            for (size_t j = 0; j < p; ++j) X[ii * p + j] = row[j];
            (i < n ? ytr : yte)[ii] = yy;
        }
        const Vec b = ols(Xtr, ytr, n, p);
        double mtr = 0;
        for (double v : ytr) mtr += v;
        mtr /= static_cast<double>(n);
        double sse = 0, sst = 0, sse_te = 0, sst_te = 0;
        for (size_t i = 0; i < n; ++i) {
            const double e = ytr[i] - predict(b, Xtr, i, p);
            sse += e * e; sst += (ytr[i] - mtr) * (ytr[i] - mtr);
            const double et = yte[i] - predict(b, Xte, i, p);
            sse_te += et * et; sst_te += (yte[i] - mtr) * (yte[i] - mtr);   // 样本外的基准是训练集均值
        }
        const double r2 = 1 - sse / sst;
        s_r2 += r2;
        s_adj += 1 - (1 - r2) * static_cast<double>(n - 1) / static_cast<double>(n - p - 1);
        s_oos += 1 - sse_te / sst_te;
    }
    std::printf("noise k %zu in_r2 %.6f adj_r2 %.6f oos_r2 %.6f\n", k, s_r2 / reps, s_adj / reps, s_oos / reps);
}

// 一元回归的 R² 和斜率的 t 值
void simple(const Vec& x, const Vec& y, double& r2, double& t) {
    const size_t n = x.size();
    double mx = 0, my = 0;
    for (size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= static_cast<double>(n); my /= static_cast<double>(n);
    double sxx = 0, sxy = 0, syy = 0;
    for (size_t i = 0; i < n; ++i) { sxx += (x[i] - mx) * (x[i] - mx); sxy += (x[i] - mx) * (y[i] - my); syy += (y[i] - my) * (y[i] - my); }
    const double b = sxy / sxx, sse = syy - b * sxy;
    r2 = 1 - sse / syy;
    t = b / std::sqrt(sse / static_cast<double>(n - 2) / sxx);
}

void spurious(size_t n, int reps, uint64_t seed) {
    double lr = 0, lt = 0, dr = 0, dt = 0;
    for (int r = 0; r < reps; ++r) {
        const Vec z = normals(seed + static_cast<uint64_t>(r), 2 * n);
        Vec X(n), Y(n), dx(n - 1), dy(n - 1);
        double ax = 0, ay = 0;
        for (size_t i = 0; i < n; ++i) { X[i] = (ax += z[i]); Y[i] = (ay += z[n + i]); }
        for (size_t i = 0; i + 1 < n; ++i) { dx[i] = X[i + 1] - X[i]; dy[i] = Y[i + 1] - Y[i]; }
        double r2, t;
        simple(X, Y, r2, t); lr += r2; lt += std::fabs(t) > 2;
        simple(dx, dy, r2, t); dr += r2; dt += std::fabs(t) > 2;
    }
    std::printf("spurious level_r2 %.6f level_t_gt2 %.6f diff_r2 %.6f diff_t_gt2 %.6f\n", lr / reps, lt / reps, dr / reps, dt / reps);
}

void timing(double rho, size_t n, uint64_t seed) {
    const Vec z = normals(seed, 2 * n);
    double m = 0, s2 = 0;
    Vec pnl(n);
    for (size_t i = 0; i < n; ++i) {
        const double r = rho * z[i] + std::sqrt(1 - rho * rho) * z[n + i];
        pnl[i] = z[i] * r;                                   // 持仓 = 预测值
        m += pnl[i];
    }
    m /= static_cast<double>(n);
    for (double v : pnl) s2 += (v - m) * (v - m);
    const double sd = std::sqrt(s2 / static_cast<double>(n));
    std::printf("timing sharpe_sim %.6f sharpe_theory %.6f\n", m / sd * std::sqrt(252.0), rho / std::sqrt(1 + rho * rho) * std::sqrt(252.0));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "noise") { size_t n, k; int reps; uint64_t s; std::cin >> n >> k >> reps >> s; noise(n, k, reps, s); }
    else if (mode == "spurious") { size_t n; int reps; uint64_t s; std::cin >> n >> reps >> s; spurious(n, reps, s); }
    else if (mode == "timing") { double rho; size_t n; uint64_t s; std::cin >> rho >> n >> s; timing(rho, n, s); }
    return 0;
}
