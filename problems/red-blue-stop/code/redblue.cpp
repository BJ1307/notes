// 红蓝翻牌最优停止的动态规划（不放回，随时可停）。
// 用法：redblue R B
// 输出三行：flip 期望 停下的分数 / zero 期望 停下的分数 / continuing 期望
//   flip：红牌让分数 k 变成 −k；zero：红牌让分数清零；continuing：红牌 −1 但继续
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

int R, B;

// V[r][b]：还剩 r 张红、b 张蓝时的最优期望；分数 k = B − b（已经翻出的蓝都在手里）
double solve(bool flip, int& kstar) {
    std::vector<std::vector<double>> V(R + 1, std::vector<double>(B + 1, 0.0));
    std::vector<std::vector<char>> stop(R + 1, std::vector<char>(B + 1, 1));
    for (int b = 0; b <= B; ++b) {
        int k = B - b;
        double red = flip ? -k : 0.0;                         // 红牌的结算
        for (int r = 0; r <= R; ++r) {
            if (b == 0) { V[r][b] = k; continue; }            // 只剩红牌：停
            double draw = double(b) / (r + b) * V[r][b - 1] + double(r) / (r + b) * red;
            stop[r][b] = draw <= k + 1e-12;                   // 一样好时取停
            V[r][b] = std::max<double>(k, draw);
        }
    }
    kstar = B;                                                // 沿“一直翻到蓝”的路径找第一次停
    for (int b = B; b >= 0; --b)
        if (stop[R][b]) { kstar = B - b; break; }
    return V[R][B];
}

int main(int argc, char** argv) {
    R = argc > 1 ? std::atoi(argv[1]) : 1;
    B = argc > 2 ? std::atoi(argv[2]) : 10;
    int k1, k2;
    double v1 = solve(true, k1), v2 = solve(false, k2);
    std::printf("flip %.9f %d\n", v1, k1);
    std::printf("zero %.9f %d\n", v2, k2);
    // 红牌 −1 但继续：W[r][b] = max(0, 蓝·(1 + W[r][b−1]) + 红·(−1 + W[r−1][b]))
    std::vector<std::vector<double>> W(R + 1, std::vector<double>(B + 1, 0.0));
    for (int r = 0; r <= R; ++r)
        for (int b = 0; b <= B; ++b) {
            if (r + b == 0) continue;
            double go = 0;
            if (b) go += double(b) / (r + b) * (1 + W[r][b - 1]);
            if (r) go += double(r) / (r + b) * (-1 + W[r - 1][b]);
            W[r][b] = std::max(0.0, go);
        }
    std::printf("continuing %.9f\n", W[R][B]);
}
