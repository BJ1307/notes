// 围圈传牌：模拟 n 人各自随机往左或往右传牌，数手里没牌的人。
// 用法：circlepass n 次数     输出 "均值 方差"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    int n = std::atoi(argv[1]);
    long T = std::atol(argv[2]);
    std::mt19937_64 rng(4);
    std::bernoulli_distribution right(0.5);
    std::vector<int> d(n), cards(n);
    double s = 0, s2 = 0;
    for (long t = 0; t < T; ++t) {
        std::fill(cards.begin(), cards.end(), 0);
        for (int i = 0; i < n; ++i) {
            d[i] = right(rng);                                   // 1 往右，0 往左
            ++cards[(i + (d[i] ? 1 : n - 1)) % n];               // 牌到了邻居手里
        }
        int empty = 0;
        for (int i = 0; i < n; ++i) empty += cards[i] == 0;
        s += empty; s2 += double(empty) * empty;
    }
    double m = s / T;
    std::printf("%.4f %.4f\n", m, s2 / T - m * m);
}
