// 第 78 题：按不同的"录取规则"挑出一部分人，看两个原本不相关的分数在被挑中的人里相关系数是多少（C++17）。
// 用法（stdin）：N SEED Q   生成 N 个人（和 Python 相同的随机数），录取比例 Q，输出每条规则下的人数和相关系数
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <vector>

std::vector<double> normals(uint64_t seed, size_t n) {     // splitmix64 + Box–Muller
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

double quantile(std::vector<double> v, double p) {           // 和 numpy 默认的线性插值相同
    std::sort(v.begin(), v.end());
    const double pos = static_cast<double>(v.size() - 1) * p;
    const size_t lo = static_cast<size_t>(std::floor(pos));
    if (lo + 1 >= v.size()) return v.back();
    return v[lo] + (pos - static_cast<double>(lo)) * (v[lo + 1] - v[lo]);
}

double inv_phi(double p) {                                   // 标准正态分布函数的反函数，二分
    double lo = -10, hi = 10;
    for (int i = 0; i < 100; ++i) {
        const double mid = (lo + hi) / 2;
        (0.5 * (1 + std::erf(mid / std::sqrt(2.0))) < p ? lo : hi) = mid;
    }
    return (lo + hi) / 2;
}

// 只对被选中的人算相关系数：一遍求均值，一遍求协方差
void report(const char* name, const std::vector<double>& x, const std::vector<double>& y,
            const std::function<bool(size_t)>& chosen) {
    double n = 0, mx = 0, my = 0;
    for (size_t i = 0; i < x.size(); ++i)
        if (chosen(i)) { n += 1; mx += x[i]; my += y[i]; }
    mx /= n; my /= n;
    double sxx = 0, syy = 0, sxy = 0;
    for (size_t i = 0; i < x.size(); ++i)
        if (chosen(i)) {
            const double dx = x[i] - mx, dy = y[i] - my;
            sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
        }
    std::printf("%s %.0f %.10f\n", name, n, sxy / std::sqrt(sxx * syy));
}

int main() {
    size_t n;
    uint64_t seed;
    double q;
    std::cin >> n >> seed >> q;
    const auto z = normals(seed, 2 * n);
    const std::vector<double> iq(z.begin(), z.begin() + static_cast<long>(n)), eq(z.begin() + static_cast<long>(n), z.end());
    std::vector<double> sum(n);
    for (size_t i = 0; i < n; ++i) sum[i] = iq[i] + eq[i];
    const double t_iq = quantile(iq, 1 - q), t_sum = quantile(sum, 1 - q);
    const double t_and = inv_phi(1 - std::sqrt(q)), t_or = inv_phi(std::sqrt(1 - q));
    report("none", iq, eq, [](size_t) { return true; });
    report("iq", iq, eq, [&](size_t i) { return iq[i] > t_iq; });                       // 只看智商
    report("and", iq, eq, [&](size_t i) { return iq[i] > t_and && eq[i] > t_and; });    // 两项都要过线
    report("sum", iq, eq, [&](size_t i) { return sum[i] > t_sum; });                    // 看总分（补偿式）
    report("or", iq, eq, [&](size_t i) { return iq[i] > t_or || eq[i] > t_or; });       // 任一项突出
    return 0;
}
