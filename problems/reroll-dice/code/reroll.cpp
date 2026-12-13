// 重掷骰子游戏：n 面骰子，阈值 k（≥ k 就留）。算“赢 + 平局一半”的矩阵（乘以 2n⁴ 变成整数），
// 找每个阈值的最优反应和对称均衡；再用二分法求连续版本的均衡阈值。
// 用法：reroll n    输出：br k 最优反应…… / eq 对称均衡的阈值…… / cont 连续均衡阈值
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

int n;

// 阈值 k 时最后点数 v 的概率 × n²
std::vector<long> dist(int k) {
    std::vector<long> d(n + 1, 0);
    for (int r = 1; r <= n; ++r) {
        if (r >= k) d[r] += n;                           // 留下：概率 1/n = n/n²
        else for (int s = 1; s <= n; ++s) d[s] += 1;     // 重掷：1/n × 1/n
    }
    return d;
}

long score2(int k1, int k2) {                            // (赢 + 平局/2) × 2n⁴
    auto a = dist(k1), b = dist(k2);
    long s = 0;
    for (int x = 1; x <= n; ++x)
        for (int y = 1; y <= n; ++y) {
            if (x > y) s += 2 * a[x] * b[y];
            else if (x == y) s += a[x] * b[y];
        }
    return s;
}

double cdf(double t, double x) { return x < t ? t * x : t * x + (x - t); }

int main(int argc, char** argv) {
    n = argc > 1 ? std::atoi(argv[1]) : 6;
    std::vector<int> eq;
    for (int k2 = 1; k2 <= n + 1; ++k2) {
        long best = -1;
        for (int k1 = 1; k1 <= n + 1; ++k1) best = std::max(best, score2(k1, k2));
        std::printf("br %d", k2);
        for (int k1 = 1; k1 <= n + 1; ++k1) if (score2(k1, k2) == best) {
            std::printf(" %d", k1);
            if (k1 == k2) eq.push_back(k2);
        }
        std::printf("\n");
    }
    std::printf("eq");
    for (int k : eq) std::printf(" %d", k);
    std::printf("\n");
    // 连续版本：对称均衡 t 满足 F_t(t) = ∫F_t，即 t² = (1 − t + t²)/2
    double lo = 0, hi = 1;
    for (int it = 0; it < 100; ++it) {
        double t = (lo + hi) / 2;
        double lhs = cdf(t, t), rhs = (1 - t + t * t) / 2;
        if (lhs < rhs) lo = t; else hi = t;
    }
    std::printf("cont %.12f\n", hi);
}
