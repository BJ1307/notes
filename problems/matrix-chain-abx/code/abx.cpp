// 第 48 题：A·B·X 的两种计算顺序（C++，手写循环，不用任何线性代数库）。
// 输入一行：模式
//   bench n1 n2 ...   每个 n：(A·B)·X 和 A·(B·X) 的用时、乘法次数、两种结果的最大差
//   lowmem n          额外空间 O(1) 的写法（每次现算 (B·X)_j）：时间回到 O(n³)
#include <algorithm>   // std::max
#include <chrono>      // 计时
#include <cmath>       // std::abs
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Mat = std::vector<double>;                  // 行优先存储：第 i 行第 j 列在 i*n + j

struct SplitMix64 {                               // 可复现的随机数
    std::uint64_t s;
    explicit SplitMix64(std::uint64_t seed) : s(seed) {}
    double uniform() {                            // [-1, 1)
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<double>(z >> 11) * 0x1.0p-53 * 2.0 - 1.0;
    }
};

// 原题的顺序：先 C = A·B（n×n），再 y = C·X。用 i-k-j 的循环顺序，最内层连续访问内存。
Mat left_to_right(const Mat& A, const Mat& B, const Mat& X, int n, std::uint64_t& mults) {
    Mat C(static_cast<std::size_t>(n) * n, 0.0);  // 额外空间：n² 个 double
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const double a = A[i * n + k];
            for (int j = 0; j < n; ++j) C[i * n + j] += a * B[k * n + j];   // C 的第 i 行 += a × B 的第 k 行
        }
    mults += static_cast<std::uint64_t>(n) * n * n;
    Mat y(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) y[i] += C[i * n + j] * X[j];
    mults += static_cast<std::uint64_t>(n) * n;
    return y;
}

// 优化后的顺序：先 t = B·X（n 个数），再 y = A·t。
Mat right_to_left(const Mat& A, const Mat& B, const Mat& X, int n, std::uint64_t& mults) {
    Mat t(n, 0.0);                                // 额外空间：n 个 double
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) t[i] += B[i * n + j] * X[j];
    Mat y(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) y[i] += A[i * n + j] * t[j];
    mults += 2ULL * n * n;
    return y;
}

// 额外空间 O(1)：y_i = Σ_j A_ij · (Σ_k B_jk X_k)，内层的和每次现算，不存下来。时间 O(n³)。
Mat low_memory(const Mat& A, const Mat& B, const Mat& X, int n) {
    Mat y(n, 0.0);                                // y 是输出，不算额外空间
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double t = 0;                         // 只用一个标量
            for (int k = 0; k < n; ++k) t += B[j * n + k] * X[k];
            y[i] += A[i * n + j] * t;
        }
    return y;
}

void fill(Mat& M, SplitMix64& rng) { for (double& v : M) v = rng.uniform(); }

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
            SplitMix64 rng(42);
            Mat A(static_cast<std::size_t>(n) * n), B(static_cast<std::size_t>(n) * n), X(n);
            fill(A, rng); fill(B, rng); fill(X, rng);
            std::uint64_t m1 = 0, m2 = 0;
            Mat y1, y2;
            const double t1 = time_ms([&] { y1 = left_to_right(A, B, X, n, m1); });
            const double t2 = time_ms([&] { y2 = right_to_left(A, B, X, n, m2); });
            double diff = 0, scale = 0;
            for (int i = 0; i < n; ++i) { diff = std::max(diff, std::abs(y1[i] - y2[i])); scale = std::max(scale, std::abs(y1[i])); }
            std::printf("n %d left_ms %.3f right_ms %.4f left_mults %llu right_mults %llu maxdiff %.3e rel %.3e\n", n, t1, t2,
                        static_cast<unsigned long long>(m1), static_cast<unsigned long long>(m2), diff, diff / scale);
        }
    } else if (mode == "lowmem") {
        int n; std::cin >> n;
        SplitMix64 rng(7);
        Mat A(static_cast<std::size_t>(n) * n), B(static_cast<std::size_t>(n) * n), X(n);
        fill(A, rng); fill(B, rng); fill(X, rng);
        std::uint64_t m = 0;
        Mat y0;
        const double t0 = time_ms([&] { y0 = low_memory(A, B, X, n); });
        Mat y2;
        const double t2 = time_ms([&] { y2 = right_to_left(A, B, X, n, m); });
        double diff = 0;
        for (int i = 0; i < n; ++i) diff = std::max(diff, std::abs(y0[i] - y2[i]));
        std::printf("n %d lowmem_ms %.3f right_ms %.4f maxdiff %.3e\n", n, t0, t2, diff);
    }
    return 0;
}
