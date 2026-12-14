#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

class SlidingVariance {
    std::vector<double> buf;
    size_t i = 0, n = 0;
    double mean = 0, m2 = 0;

public:
    explicit SlidingVariance(size_t k) : buf(k) {
        if (k < 2) throw std::invalid_argument("k < 2");
    }

    double push(double x) {
        const size_t k = buf.size();
        if (n < k) {
            ++n;
            double d = x - mean;
            mean += d / n;
            m2 += d * (x - mean);
        } else {
            double o = buf[i];
            double m = mean + (x - o) / k;
            m2 += (x - o) * (x - m + o - mean);
            mean = m;
        }
        buf[i] = x;
        i = (i + 1) % k;
        return n > 1 ? std::fmax(m2, 0.0) / (n - 1) : NAN;
    }
};

int main() {
    size_t k;
    std::cin >> k;
    SlidingVariance sv(k);
    double x;
    while (std::cin >> x) std::printf("%.4f\n", sv.push(x));
    return 0;
}
