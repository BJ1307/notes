// 检查 uniform_resampler.hpp：接受率、各档占比，以及越界、NaN、右端点
#include <cmath>
#include <cstdio>
#include <limits>
#include "uniform_resampler.hpp"

int main() {
    UniformResampler r(0.0, 1.0, 20, 1);
    std::mt19937_64 src(0);
    const int N = 2'000'000;
    std::size_t kept = 0, hist[10] = {};
    for (int i = 0; i < N; ++i) {
        const double u = static_cast<double>(src() >> 11) * 0x1.0p-53;
        const double x = (-1.0 + std::sqrt(1.0 + 15.0 * u)) / 3.0;   // 偏斜分布 f(x) = (1 + 3x) / 2.5
        if (r.offer(x)) { ++kept; ++hist[std::min(static_cast<int>(x * 10), 9)]; }
    }
    std::printf("%.4f\n", double(kept) / N);
    for (auto h : hist) std::printf("%.4f ", double(h) / kept);
    std::printf("\n");
    UniformResampler e(0.0, 1.0, 4, 1);                               // 4 格，喂 5 个边界值
    for (double x : {-1e300, std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1e300}) e.offer(x);
    for (auto c : e.counts()) std::printf("%llu ", static_cast<unsigned long long>(c));
    std::printf("\n");
}
