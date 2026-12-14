#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

class UniformResampler {
public:
    UniformResampler(double lo, double hi, int k, unsigned seed = 1)
        : lo_(lo), w_((hi - lo) / k), k_(k), cnt_(k, 0), at_min_(k), rng_(seed) {}

    bool offer(double x) {
        int j = static_cast<int>((x - lo_) / w_);
        j = std::min(std::max(j, 0), k_ - 1);
        long long c = cnt_[j]++;
        if (c == min_ && --at_min_ == 0) {
            ++min_;
            at_min_ = std::count(cnt_.begin(), cnt_.end(), min_);
        }
        return u_(rng_) * cnt_[j] < min_;
    }

private:
    double lo_, w_;
    int k_;
    std::vector<long long> cnt_;
    long long min_ = 0;
    long long at_min_;
    std::mt19937 rng_;
    std::uniform_real_distribution<double> u_{0.0, 1.0};
};

int main() {
    std::mt19937 src(0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    UniformResampler rs(0.0, 1.0, 20);
    const int n = 1000000;
    std::vector<int> share(10, 0);
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        double x = (-1.0 + std::sqrt(1.0 + 15.0 * u(src))) / 3.0;
        if (rs.offer(x)) {
            ++kept;
            ++share[std::min(static_cast<int>(x * 10), 9)];
        }
    }
    std::printf("accept %.3f\n", static_cast<double>(kept) / n);
    for (int s : share) std::printf("%.3f ", static_cast<double>(s) / kept);
    std::printf("\n");
    return 0;
}
