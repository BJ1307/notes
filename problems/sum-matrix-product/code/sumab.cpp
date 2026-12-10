// 第 50 题：A·B 所有元素之和的三种算法（C++，手写循环）。
// 输入一行：bench n1 n2 ...   对每个 n：原写法（n ≤ 1000 才跑）、O(n) 额外空间、O(1) 额外空间 的用时和结果
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;                 // 按行存的 n×n 矩阵：第 i 行第 j 列在 i*n + j

struct SplitMix64 {
    std::uint64_t s;
    explicit SplitMix64(std::uint64_t seed) : s(seed) {}
    double uniform() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<double>(z >> 11) * 0x1.0p-53 * 2.0 - 1.0;
    }
};

// 原写法：先算 C = A·B（n² 个数的临时矩阵，n³ 次乘法），再把 C 的元素加起来
double original(const Vec& A, const Vec& B, int n) {
    Vec C(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const double a = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += a * B[k * n + j];
        }
    double s = 0;
    for (double v : C) s += v;
    return s;
}

// O(n) 额外空间：一遍按行扫 A，把每个元素加到它所在列的和上（内存连续）；再点乘 B 的行和
double fast_on(const Vec& A, const Vec& B, int n) {
    Vec col(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) col[k] += A[i * n + k];
    double s = 0;
    for (int k = 0; k < n; ++k) {
        double row = 0;
        for (int j = 0; j < n; ++j) row += B[k * n + j];
        s += col[k] * row;
    }
    return s;
}

// O(1) 额外空间：对每个 k，竖着走 A 的第 k 列（每一步跳 n 个 double，缓存不友好），横着走 B 的第 k 行
double fast_o1(const Vec& A, const Vec& B, int n) {
    double s = 0;
    for (int k = 0; k < n; ++k) {
        double col = 0, row = 0;
        for (int i = 0; i < n; ++i) col += A[i * n + k];
        for (int j = 0; j < n; ++j) row += B[k * n + j];
        s += col * row;
    }
    return s;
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
    if (mode == "bench") {
        int n;
        while (std::cin >> n) {
            SplitMix64 g(42);
            Vec A(static_cast<std::size_t>(n) * n), B(static_cast<std::size_t>(n) * n);
            for (double& v : A) v = g.uniform();
            for (double& v : B) v = g.uniform();
            double s0 = NAN, s1 = 0, s2 = 0, t0 = NAN;
            if (n <= 1000) t0 = time_ms([&] { s0 = original(A, B, n); });
            const double t1 = time_ms([&] { s1 = fast_on(A, B, n); });
            const double t2 = time_ms([&] { s2 = fast_o1(A, B, n); });
            std::printf("n %d original_ms %.3f on_ms %.3f o1_ms %.3f original %.10f on %.10f o1 %.10f\n",
                        n, t0, t1, t2, s0, s1, s2);
        }
    }
    return 0;
}
