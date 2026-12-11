// 考场版：最近 k 个数的平均（LeetCode 346）和方差。输入：k，然后一串数；每个数输出“平均 方差”。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

class MovingAverage {
    std::vector<double> buf;
    size_t i = 0, n = 0;
    double s = 0;
public:
    explicit MovingAverage(size_t k) : buf(k) { if (k == 0) throw std::invalid_argument("k = 0"); }
    double next(double x) {
        if (n == buf.size()) s -= buf[i]; else ++n;
        buf[i] = x; s += x;
        i = (i + 1) % buf.size();
        return s / n;
    }
};

class SlidingVariance {
    std::vector<double> buf;
    size_t i = 0, n = 0;
    double mean = 0, m2 = 0;
public:
    explicit SlidingVariance(size_t k) : buf(k) { if (k < 2) throw std::invalid_argument("k < 2"); }
    double push(double x) {
        const size_t k = buf.size();
        if (n < k) { ++n; double d = x - mean; mean += d / n; m2 += d * (x - mean); }
        else { double o = buf[i], m = mean + (x - o) / k; m2 += (x - o) * (x - m + o - mean); mean = m; }
        buf[i] = x; i = (i + 1) % k;
        return n > 1 ? std::fmax(m2, 0.0) / (n - 1) : NAN;
    }
};

int main() {
    size_t k; std::cin >> k;
    MovingAverage ma(k); SlidingVariance sv(k);
    double x;
    while (std::cin >> x) { const double a = ma.next(x), v = sv.push(x); std::printf("%.10f %.10f\n", a, v); }
}
