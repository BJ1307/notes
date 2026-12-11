// 第 86 题：历史很短的新特征怎么加进已有的模型（C++17，只用标准库）。
// 和 Python 用同样的随机数生成面板，跑四种做法，输出检验期的平均 IC 和 R²。
// 用法（stdin）：SEED
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <vector>

constexpr int N = 100, K = 10, T_TRAIN = 2000, T_NEW = 1940, T_TEST = 250;
constexpr double GAMMA = 0.04, RHO = 0.7;

std::vector<double> normals(uint64_t seed, size_t n) {      // splitmix64 + Box–Muller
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

struct Row { double x[K]; double z, y; int t; };

std::vector<Row> make_panel(uint64_t seed) {
    const int days = T_TRAIN + T_TEST;
    const size_t rows = static_cast<size_t>(N) * days;
    const auto g = normals(seed, (K + 2) * rows);            // 每行 K + 2 个：X1..XK、V、ε
    std::vector<Row> p(rows);
    double beta[K];
    for (int k = 0; k < K; ++k) beta[k] = 0.03 * std::pow(0.8, k);
    for (size_t r = 0; r < rows; ++r) {
        const double* u = &g[r * (K + 2)];
        Row& w = p[r];
        double xb = 0;
        for (int k = 0; k < K; ++k) { w.x[k] = u[k]; xb += beta[k] * u[k]; }
        w.z = RHO * u[0] + std::sqrt(1 - RHO * RHO) * u[K];
        w.y = xb + GAMMA * w.z + u[K + 1];
        w.t = static_cast<int>(r / N);                        // 先按天、再按股票
    }
    return p;
}

// 带截距的最小二乘：正规方程 (DᵀD) b = Dᵀy，高斯消元（列主元）。D 的每一行由 design(row, out) 填出来
std::vector<double> ols(const std::vector<Row>& p, const std::function<bool(const Row&)>& use,
                        const std::function<void(const Row&, double*)>& design, int m, const std::function<double(const Row&)>& target) {
    const int q = m + 1;                                     // 加上截距
    std::vector<double> A(static_cast<size_t>(q * q), 0.0), b(static_cast<size_t>(q), 0.0), d(static_cast<size_t>(q));
    for (const auto& r : p) {
        if (!use(r)) continue;
        d[0] = 1.0;
        design(r, &d[1]);
        const double y = target(r);
        for (int i = 0; i < q; ++i) {
            b[static_cast<size_t>(i)] += d[static_cast<size_t>(i)] * y;
            for (int j = 0; j < q; ++j) A[static_cast<size_t>(i * q + j)] += d[static_cast<size_t>(i)] * d[static_cast<size_t>(j)];
        }
    }
    for (int c = 0; c < q; ++c) {                            // 高斯消元
        int piv = c;
        for (int r = c + 1; r < q; ++r)
            if (std::fabs(A[static_cast<size_t>(r * q + c)]) > std::fabs(A[static_cast<size_t>(piv * q + c)])) piv = r;
        for (int j = 0; j < q; ++j) std::swap(A[static_cast<size_t>(c * q + j)], A[static_cast<size_t>(piv * q + j)]);
        std::swap(b[static_cast<size_t>(c)], b[static_cast<size_t>(piv)]);
        for (int r = c + 1; r < q; ++r) {
            const double f = A[static_cast<size_t>(r * q + c)] / A[static_cast<size_t>(c * q + c)];
            for (int j = c; j < q; ++j) A[static_cast<size_t>(r * q + j)] -= f * A[static_cast<size_t>(c * q + j)];
            b[static_cast<size_t>(r)] -= f * b[static_cast<size_t>(c)];
        }
    }
    std::vector<double> x(static_cast<size_t>(q));
    for (int i = q - 1; i >= 0; --i) {                       // 回代
        double s = b[static_cast<size_t>(i)];
        for (int j = i + 1; j < q; ++j) s -= A[static_cast<size_t>(i * q + j)] * x[static_cast<size_t>(j)];
        x[static_cast<size_t>(i)] = s / A[static_cast<size_t>(i * q + i)];
    }
    return x;
}

void evaluate(const char* name, const std::vector<Row>& p, const std::function<double(const Row&)>& pred) {
    double ic_sum = 0, sse = 0, sy = 0, syy = 0;
    long cnt = 0;
    for (int t = T_TRAIN; t < T_TRAIN + T_TEST; ++t) {      // 检验期每天的横截面相关系数
        double mp = 0, my = 0;
        for (int i = 0; i < N; ++i) { const Row& r = p[static_cast<size_t>(t * N + i)]; mp += pred(r); my += r.y; }
        mp /= N; my /= N;
        double spy = 0, spp = 0, syy_d = 0;
        for (int i = 0; i < N; ++i) {
            const Row& r = p[static_cast<size_t>(t * N + i)];
            const double a = pred(r) - mp, c = r.y - my;
            spy += a * c; spp += a * a; syy_d += c * c;
            sse += (r.y - pred(r)) * (r.y - pred(r));
            sy += r.y; syy += r.y * r.y; ++cnt;
        }
        ic_sum += spy / std::sqrt(spp * syy_d);
    }
    const double sst = syy - sy * sy / static_cast<double>(cnt);
    std::printf("%s ic %.10f r2 %.10f\n", name, ic_sum / T_TEST, 1 - sse / sst);
}

int main() {
    uint64_t seed;
    std::cin >> seed;
    const auto p = make_panel(seed);
    auto all_train = [](const Row& r) { return r.t < T_TRAIN; };
    auto overlap = [](const Row& r) { return r.t >= T_NEW && r.t < T_TRAIN; };
    auto Xonly = [](const Row& r, double* d) { for (int k = 0; k < K; ++k) d[k] = r.x[k]; };
    auto XZ = [](const Row& r, double* d) { for (int k = 0; k < K; ++k) d[k] = r.x[k]; d[K] = r.z; };
    auto Y = [](const Row& r) { return r.y; };
    auto lin = [](const std::vector<double>& b, const Row& r) {   // b[0] + Σ b[k+1]·x_k
        double s = b[0];
        for (int k = 0; k < K; ++k) s += b[static_cast<size_t>(k + 1)] * r.x[k];
        return s;
    };
    // 1. 只用老特征、全部训练期
    const auto b0 = ols(p, all_train, Xonly, K, Y);
    evaluate("old_only", p, [&](const Row& r) { return lin(b0, r); });
    // 2. 只用重叠的 60 天、全部一起回归
    const auto b1 = ols(p, overlap, XZ, K + 1, Y);
    evaluate("overlap_only", p, [&](const Row& r) { return lin(b1, r) + b1[K + 1] * r.z; });
    // 3. 两步：老模型 + 新特征的增量
    const auto dz = ols(p, overlap, Xonly, K, [](const Row& r) { return r.z; });        // Z ≈ c + X·d
    double num = 0, den = 0;
    for (const auto& r : p) {
        if (!overlap(r)) continue;
        const double zp = r.z - lin(dz, r);                   // Z⊥
        num += zp * (r.y - lin(b0, r));                       // Z⊥ × 老模型的残差
        den += zp * zp;
    }
    const double g = num / den;
    std::printf("gamma_perp %.10f\n", g);
    evaluate("two_step", p, [&](const Row& r) { return lin(b0, r) + g * (r.z - lin(dz, r)); });
    // 4. 缺失填 0 + 缺失指示列
    auto XZI = [](const Row& r, double* d) {
        for (int k = 0; k < K; ++k) d[k] = r.x[k];
        const bool miss = r.t < T_NEW;
        d[K] = miss ? 0.0 : r.z;
        d[K + 1] = miss ? 1.0 : 0.0;
    };
    const auto b3 = ols(p, all_train, XZI, K + 2, Y);
    evaluate("impute_indicator", p, [&](const Row& r) { return lin(b3, r) + b3[K + 1] * r.z; });
    return 0;
}
