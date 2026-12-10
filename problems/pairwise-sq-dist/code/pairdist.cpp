// 第 51 题：所有有序样本对的平方距离之和（C++，手写循环）。
// 输入一行：模式
//   example          3 个二维样本的小例子
//   bench N d        两两相减的双重循环（O(N²d) 时间、O(1) 额外空间）vs 先求均值再累加（O(Nd) 时间、O(d) 额外空间）
//   offset N d c     给数据加一个大常数 c：比较"不减均值的恒等式"和"先减均值"的精度
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;                 // N×d，按行存：第 i 个样本的第 j 维在 i*d + j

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

// 按定义：两两相减、平方、相加。C++ 里不需要临时数组，额外空间 O(1)，但时间 O(N²d)
double brute(const Vec& X, int N, int d) {
    double s = 0;
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < d; ++j) {
                const double diff = X[i * d + j] - X[k * d + j];
                s += diff * diff;
            }
    return s;
}

// 同样的双重循环，但用 long double（x86 上是 80 位）累加，当作高精度的参照值
long double brute_ld(const Vec& X, int N, int d) {
    long double s = 0;
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < d; ++j) {
                const long double diff = static_cast<long double>(X[i * d + j]) - X[k * d + j];
                s += diff * diff;
            }
    return s;
}

// 推荐：第一遍求每一维的均值（d 个数），第二遍累加 (x_ij − μ_j)²，结果乘 2N
double centered(const Vec& X, int N, int d) {
    if (N == 0) return 0.0;
    std::vector<double> mu(d, 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d; ++j) mu[j] += X[i * d + j];
    for (double& m : mu) m /= N;
    double s = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d; ++j) {
            const double c = X[i * d + j] - mu[j];
            s += c * c;
        }
    return 2.0 * N * s;
}

// 不减均值的恒等式：2N·Σ‖x‖² − 2‖Σx‖²。数学上对，但均值很大时两个大数相减，有效数字被消掉
double identity(const Vec& X, int N, int d) {
    std::vector<double> colsum(d, 0.0);
    double sq = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d; ++j) { sq += X[i * d + j] * X[i * d + j]; colsum[j] += X[i * d + j]; }
    double ss = 0;
    for (double c : colsum) ss += c * c;
    return 2.0 * N * sq - 2.0 * ss;
}

Vec make(int N, int d, double offset, std::uint64_t seed) {
    SplitMix64 g(seed);
    Vec X(static_cast<std::size_t>(N) * d);
    for (double& v : X) v = g.uniform();
    std::vector<double> mu(d, 0.0);                       // 先去均值（题目的前提），再加偏移
    for (int i = 0; i < N; ++i) for (int j = 0; j < d; ++j) mu[j] += X[i * d + j];
    for (int i = 0; i < N; ++i) for (int j = 0; j < d; ++j) X[i * d + j] += offset - mu[j] / N;
    return X;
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
    if (mode == "example") {
        Vec X{1, 2, -1, 0, 0, -2};
        std::printf("brute %.6f centered %.6f identity %.6f\n", brute(X, 3, 2), centered(X, 3, 2), identity(X, 3, 2));
    } else if (mode == "bench") {
        int N, d; std::cin >> N >> d;
        Vec X = make(N, d, 0.0, 1);
        double s0 = 0, s1 = 0;
        const double t0 = time_ms([&] { s0 = brute(X, N, d); });
        const double t1 = time_ms([&] { s1 = centered(X, N, d); });
        std::printf("N %d d %d brute_ms %.3f centered_ms %.4f brute %.6f centered %.6f\n", N, d, t0, t1, s0, s1);
    } else if (mode == "offset") {
        int N, d; double c; std::cin >> N >> d >> c;
        Vec X = make(N, d, c, 2);
        const long double ref = brute_ld(X, N, d);
        const double a = centered(X, N, d), b = identity(X, N, d), e = brute(X, N, d);
        std::printf("offset %.0e reference %.10Le centered_rel %.2e identity_rel %.2e brute_rel %.2e\n", c, ref,
                    static_cast<double>(std::fabs((a - ref) / ref)), static_cast<double>(std::fabs((b - ref) / ref)),
                    static_cast<double>(std::fabs((e - ref) / ref)));
    }
    return 0;
}
