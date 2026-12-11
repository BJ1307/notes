// Monopoly 加倍：网格上的值迭代求门槛，再用蒙特卡洛检查期望。
// 用法：./doubling N games      （N 是胜率网格的格数，门槛要落在格点上，比如 40）
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using Vec = std::vector<double>;

// 继续等一步：胜率等概率上下走一格，价值取两个邻居的平均
static double cont(const Vec& V, int i) { return 0.5 * (V[i - 1] + V[i + 1]); }

// 把 -0.0000 这种舍入噪声显示成 0
static double clean(double x) { return std::fabs(x) < 5e-10 ? 0.0 : x; }

int main(int argc, char** argv) {
    int N = argc > 1 ? std::atoi(argv[1]) : 40;
    int games = argc > 2 ? std::atoi(argv[2]) : 200000;

    // ---------- 值迭代 ----------
    Vec O(N + 1), T(N + 1), C(N + 1), O1(N + 1);  // 我们有权 / 对方有权 / 居中 / 只有我们能加倍一次
    for (int i = 0; i <= N; ++i) O[i] = T[i] = C[i] = O1[i] = 2.0 * i / N - 1;
    for (int it = 0; it < 1000000; ++it) {
        double diff = 0;
        for (int i = 1; i < N; ++i) {
            double p = double(i) / N;
            double us = std::min(1.0, 2 * T[i]);     // 我们加倍：他弃 +1，或跟（他拿权）2T
            double them = std::max(-1.0, 2 * O[i]);  // 他加倍：我们弃 -1，或跟（我们拿权）2O
            double once = std::min(1.0, 2 * (2 * p - 1));
            double nO = std::max(cont(O, i), us);
            double nT = std::min(cont(T, i), them);
            double nC = std::max(us, std::min(cont(C, i), them));
            double nO1 = std::max(cont(O1, i), once);
            diff = std::max({diff, std::fabs(nO - O[i]), std::fabs(nT - T[i]),
                             std::fabs(nC - C[i]), std::fabs(nO1 - O1[i])});
            O[i] = nO; T[i] = nT; C[i] = nC; O1[i] = nO1;  // 就地更新（高斯-赛德尔），收敛更快
        }
        if (diff < 1e-13) break;
    }
    const double tol = 1e-9;
    int take = 0, dbl = 0, dbl1 = 0;
    while (2 * O[take] < -1 - tol) ++take;                      // 最小的、跟注不比弃牌差的格点
    while (std::min(1.0, 2 * T[dbl]) < O[dbl] - tol) ++dbl;     // 最小的、加倍不比等待差的格点
    while (std::min(1.0, 2 * (2.0 * dbl1 / N - 1)) < O1[dbl1] - tol) ++dbl1;
    std::printf("只有我们能加倍：加倍点 %.3f，p=0.5 的价值 %.4f\n", double(dbl1) / N, O1[N / 2]);
    std::printf("双方都能加倍：跟注点 %.3f，加倍点 %.3f，居中价值 %.4f，有权一方价值 %.4f\n",
                double(take) / N, double(dbl) / N, clean(C[N / 2]), O[N / 2]);

    // ---------- 蒙特卡洛 1：只有我们能加倍，在 0.75 加倍（他刚好无差别，按跟注算） ----------
    std::mt19937_64 rng(7);
    std::bernoulli_distribution up(0.5);
    const int q3 = int(std::lround(0.75 * N));
    double sum = 0, sum2 = 0;
    for (int g = 0; g < games; ++g) {
        int pos = N / 2;
        double stake = 1;
        while (pos > 0 && pos < N) {
            pos += up(rng) ? 1 : -1;
            if (stake == 1 && pos == q3) stake = 2;   // 加倍一次，他跟
        }
        double pay = pos == N ? stake : -stake;
        sum += pay; sum2 += pay * pay;
    }
    double mean = sum / games, se = std::sqrt((sum2 / games - mean * mean) / games);
    std::printf("模拟（只有我们加倍，0.75）：平均收益 %.4f ± %.4f（理论 1/3）\n", mean, se);

    // ---------- 蒙特卡洛 2：双方都按 80%（加倍）/ 20%（跟注） ----------
    long long doublings = 0, twoPlus = 0;
    double paySum = 0;
    for (int g = 0; g < games; ++g) {
        int pos = N / 2, owner = 0, k = 0;  // owner：0 居中，1 我们有权，2 对方有权
        const int hiN = int(std::lround(0.8 * N)), loN = int(std::lround(0.2 * N));
        while (pos > 0 && pos < N) {
            pos += up(rng) ? 1 : -1;
            if (owner != 2 && pos == hiN) { owner = 2; ++k; }       // 我们加倍，他在 20% 刚好跟
            else if (owner != 1 && pos == loN) { owner = 1; ++k; }  // 他加倍，我们在 20% 刚好跟
        }
        double stake = std::ldexp(1.0, k);  // 2^k
        paySum += pos == N ? stake : -stake;
        doublings += k;
        twoPlus += k >= 2;
    }
    std::printf("模拟（双方 80%%/20%%）：平均加倍 %.4f 次（理论 4/3），加倍至少 2 次的比例 %.4f（理论 1/4），"
                "平均收益 %.3f（理论 0，方差无穷大，所以很吵）\n",
                double(doublings) / games, double(twoPlus) / games, paySum / games);
    return 0;
}
