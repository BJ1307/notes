// Shepp 的罐子：g 个 +1、b 个 −1，不放回，随时停。动态规划求 V(G, B)。
// 用法：shepp G B     输出 "V 值"，以及每个 b 时继续摸所需的最少好球数
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    int G = std::atoi(argv[1]), B = std::atoi(argv[2]);
    std::vector<std::vector<double>> V(G + 1, std::vector<double>(B + 1, 0.0));
    for (int g = 0; g <= G; ++g)
        for (int b = 0; b <= B; ++b) {
            if (g == 0) { V[g][b] = 0; continue; }              // 只剩坏球：停
            if (b == 0) { V[g][b] = g; continue; }              // 只剩好球：全摸
            double go = double(g) / (g + b) * (1 + V[g - 1][b]) + double(b) / (g + b) * (-1 + V[g][b - 1]);
            V[g][b] = std::max(0.0, go);
        }
    std::printf("V %.10f\n", V[G][B]);
    for (int b = 1; b <= B; ++b) {
        int need = -1;
        for (int g = 1; g <= G; ++g) {
            double go = double(g) / (g + b) * (1 + V[g - 1][b]) + double(b) / (g + b) * (-1 + V[g][b - 1]);
            if (go > 1e-12) { need = g; break; }
        }
        std::printf("b %d need %d\n", b, need);
    }
}
