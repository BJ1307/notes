#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

class MovingAverage {
    std::vector<double> buf;
    size_t i = 0, n = 0;
    double s = 0;

public:
    explicit MovingAverage(size_t k) : buf(k) {
        if (k == 0) throw std::invalid_argument("k = 0");
    }

    double next(double x) {
        if (n == buf.size()) s -= buf[i];
        else ++n;
        buf[i] = x;
        s += x;
        i = (i + 1) % buf.size();
        return s / n;
    }
};

int main() {
    size_t k;
    std::cin >> k;
    MovingAverage ma(k);
    double x;
    while (std::cin >> x) std::printf("%.4f\n", ma.next(x));
    return 0;
}
