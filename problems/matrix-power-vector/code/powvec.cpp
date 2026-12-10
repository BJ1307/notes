// 第 49 题：A^k x 的三种算法（C++，手写循环）。
// 输入一行：模式
//   check n k          三种方法的结果差和乘法次数（原写法只在 k 不大时跑）
//   bench n k1 k2 ...  矩阵乘向量循环 vs 二进制拆分 的用时
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<double>;                 // 向量，或者按行存的 n×n 矩阵（第 i 行第 j 列在 i*n + j）

struct SplitMix64 {
    std::uint64_t s;
    explicit SplitMix64(std::uint64_t seed) : s(seed) {}
    double uniform() {                           // [-1, 1)
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<double>(z >> 11) * 0x1.0p-53 * 2.0 - 1.0;
    }
};

struct Count { std::uint64_t mults = 0; int mm = 0, mv = 0; };   // 标量乘法次数、矩阵乘矩阵次数、矩阵乘向量次数

Vec matmul(const Vec& P, const Vec& Q, int n, Count& c) {         // n×n 乘 n×n，i-k-j 顺序
    Vec C(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const double a = P[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += a * Q[k * n + j];
        }
    c.mults += static_cast<std::uint64_t>(n) * n * n; ++c.mm;
    return C;
}

Vec matvec(const Vec& P, const Vec& v, int n, Count& c) {         // n×n 乘长度 n 的向量
    Vec y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0;
        for (int j = 0; j < n; ++j) s += P[i * n + j] * v[j];
        y[i] = s;
    }
    c.mults += static_cast<std::uint64_t>(n) * n; ++c.mv;
    return y;
}

// 原写法：Y = I；重复 k 次 Y = Y·A；最后 Y·x
Vec original(const Vec& A, const Vec& x, int n, long long k, Count& c) {
    Vec Y(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) Y[i * n + i] = 1.0;
    for (long long t = 0; t < k; ++t) Y = matmul(Y, A, n, c);
    return matvec(Y, x, n, c);
}

// 改法 1：k 次矩阵乘向量。k = 0 时返回 x 的副本。
Vec power_matvec(const Vec& A, const Vec& x, int n, long long k, Count& c) {
    if (k < 0) throw std::invalid_argument("k must be nonnegative");
    Vec y = x;
    for (long long t = 0; t < k; ++t) y = matvec(A, y, n, c);
    return y;
}

// 改法 2：二进制拆分，只平方矩阵，凡是这一位为 1 就把 A^(2^i) 乘到向量上
Vec power_squaring(const Vec& A, const Vec& x, int n, long long k, Count& c) {
    if (k < 0) throw std::invalid_argument("k must be nonnegative");
    Vec y = x, P = A;
    while (k > 0) {
        if (k & 1) y = matvec(P, y, n, c);
        k >>= 1;
        if (k > 0) P = matmul(P, P, n, c);       // 最高位之后不再需要平方
    }
    return y;
}

// 随机矩阵，再除以谱半径的估计：反复乘一个向量，记下每步长度放大的倍数，取几何平均
std::pair<Vec, Vec> make(int n, std::uint64_t seed) {
    SplitMix64 g(seed);
    Vec A(static_cast<std::size_t>(n) * n), x(n);
    for (double& v : A) v = g.uniform();
    for (double& v : x) v = g.uniform();
    Count dummy;
    Vec v = x; double logsum = 0; const int m = 400;
    for (int t = 0; t < m; ++t) {
        v = matvec(A, v, n, dummy);
        double nrm = 0; for (double e : v) nrm += e * e;
        nrm = std::sqrt(nrm);
        logsum += std::log(nrm);
        for (double& e : v) e /= nrm;
    }
    const double rho = std::exp(logsum / m);
    for (double& e : A) e /= rho;
    return {A, x};
}

double max_rel_diff(const Vec& a, const Vec& b) {
    double d = 0, s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { d = std::max(d, std::abs(a[i] - b[i])); s = std::max(s, std::abs(b[i])); }
    return s > 0 ? d / s : d;
}

template <class F>
double time_ms(F&& f) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "check") {
        int n; long long k; std::cin >> n >> k;
        auto [A, x] = make(n, 1);
        Count c0, c1, c2;
        Vec y1 = power_matvec(A, x, n, k, c1), y2 = power_squaring(A, x, n, k, c2);
        std::printf("n %d k %lld matvec_mults %llu squaring_mults %llu squaring_mm %d squaring_mv %d diff %.3e\n", n, k,
                    static_cast<unsigned long long>(c1.mults), static_cast<unsigned long long>(c2.mults), c2.mm, c2.mv,
                    max_rel_diff(y2, y1));
        if (k <= 200) {
            Vec y0 = original(A, x, n, k, c0);
            std::printf("original_mults %llu diff_original %.3e\n", static_cast<unsigned long long>(c0.mults), max_rel_diff(y0, y1));
        }
    } else if (mode == "bench") {
        int n; std::cin >> n;
        auto [A, x] = make(n, 2);
        long long k;
        while (std::cin >> k) {
            Count c1, c2; Vec y1, y2;
            const double t1 = time_ms([&] { y1 = power_matvec(A, x, n, k, c1); });
            const double t2 = time_ms([&] { y2 = power_squaring(A, x, n, k, c2); });
            std::printf("n %d k %lld matvec_ms %.3f squaring_ms %.3f matvec_mults %llu squaring_mults %llu diff %.2e\n", n, k, t1, t2,
                        static_cast<unsigned long long>(c1.mults), static_cast<unsigned long long>(c2.mults), max_rel_diff(y2, y1));
        }
    }
    return 0;
}
