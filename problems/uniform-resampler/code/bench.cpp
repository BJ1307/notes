// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra -o bench bench.cpp && ./bench
#include <chrono>
#include <cmath>
#include <cstdio>
#include "uniform_resampler.hpp"

// 面试最简版：每次都扫一遍求最小值，O(k)
class NaiveResampler {
    double lo, inv_w; int k;
    std::vector<long long> cnt;
    std::mt19937_64 rng{42};
    std::uniform_real_distribution<double> U{0.0, 1.0};
public:
    NaiveResampler(double lo, double hi, int k) : lo(lo), inv_w(k / (hi - lo)), k(k), cnt(k, 0) {}
    bool offer(double x) {
        int j = std::clamp(static_cast<int>((x - lo) * inv_w), 0, k - 1);
        ++cnt[j];
        long long mn = *std::min_element(cnt.begin(), cnt.end());
        return U(rng) * cnt[j] < mn;
    }
};

template <class R>
void run(const char* name, R r, const std::vector<double>& xs) {
    std::size_t kept = 0, hist[10] = {};
    auto t0 = std::chrono::steady_clock::now();
    for (double x : xs)
        if (r.offer(x)) { ++kept; ++hist[std::min<int>(static_cast<int>(x * 10), 9)]; }
    double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / xs.size();
    std::printf("%-22s %6.2f ns/sample  acceptance=%.4f  shares:", name, ns, double(kept) / xs.size());
    for (auto h : hist) std::printf(" %.4f", double(h) / kept);
    std::printf("\n");
}

int main() {
    const std::size_t N = 20'000'000;
    std::mt19937_64 src(0);
    std::vector<double> xs(N);
    for (auto& x : xs) x = (-1.0 + std::sqrt(1.0 + 15.0 * (static_cast<double>(src() >> 11) * 0x1.0p-53))) / 3.0;
    for (int k : {20, 1024}) {
        std::printf("k = %d\n", k);
        run("  incremental min", UniformResampler(0.0, 1.0, k), xs);
        run("  naive min_element", NaiveResampler(0.0, 1.0, k), xs);
    }
}
