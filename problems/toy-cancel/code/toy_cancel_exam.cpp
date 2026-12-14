#include <cstdio>

double expected_collect_time(int n) {
    double h = 0.0;
    double total = 0.0;
    for (int k = 0; k < n; ++k) {
        h = (n + k * h) / (n - k);
        total += h;
    }
    return total;
}

int main() {
    std::printf("%.1f\n", expected_collect_time(3));
    std::printf("%.4f\n", expected_collect_time(20) / (1 << 20));
    return 0;
}
