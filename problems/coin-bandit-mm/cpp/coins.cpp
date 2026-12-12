// 硬币选择游戏的动态规划（和 code/coins.py 的 solve 同一个递推）：输出 σ 对应的游戏价值。
// 用法：./coins σ [N K]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    double sigma = argc > 1 ? std::atof(argv[1]) : 0.15;
    int N = argc > 2 ? std::atoi(argv[2]) : 100, K = argc > 3 ? std::atoi(argv[3]) : 9;
    double a = (1 / (4 * sigma * sigma) - 1) / 2;               // Beta(a, a) 的方差 = σ²
    std::vector<std::vector<double>> W(K + 1, std::vector<double>(N + 1, 0));
    for (int n = 0; n <= N; ++n) W[0][n] = 0.5 * n;             // 没有新硬币：剩下全用公平硬币
    int S = N + 2;
    for (int k = 0; k < K; ++k) {                                // 手上一枚，另外还剩 k 枚新硬币
        std::vector<double> prev(S * S, 0), cur(S * S, 0);
        for (int n = 1; n <= N; ++n) {
            double alt = std::max(0.5 * n, k >= 1 ? W[k][n] : -1e18);
            for (int h = 0; h <= N; ++h)
                for (int t = 0; h + t <= N; ++t) {
                    double p = (a + h) / (2 * a + h + t);
                    double cont = p * (1 + prev[(h + 1) * S + t]) + (1 - p) * prev[h * S + t + 1];
                    cur[h * S + t] = std::max(cont, alt);
                }
            W[k + 1][n] = cur[0];
            std::swap(prev, cur);
        }
    }
    std::printf("alpha %.6f\nvalue %.6f\n", a, W[K][N]);
    return 0;
}
