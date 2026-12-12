// 两轮按钮游戏的暴力验证：枚举第一轮所有按法 S 和所有情况，按观察到的总收益分组，
// 每组里第二轮只按“组内平均收益为正”的按钮。输出每个按法大小 k 的第二轮期望（取同样大小里的最大值）。
// 用法：buttons n g     输出每行：k 期望；最后一行：best 最大期望
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 6;
    int g = argc > 2 ? std::atoi(argv[2]) : 3;
    std::vector<int> cs;                                    // 所有情况：恰好 g 个 +1 按钮
    for (int a = 0; a < (1 << n); ++a)
        if (__builtin_popcount(a) == g) cs.push_back(a);
    std::vector<double> bestK(n + 1, -1.0);
    double best = -1.0;
    for (int S = 0; S < (1 << n); ++S) {
        int k = __builtin_popcount(S);
        // sum[v + n][i]：观察到总收益 v 的那些情况里，按钮 i 的收益之和
        std::vector<std::vector<int>> sum(2 * n + 1, std::vector<int>(n, 0));
        for (int a : cs) {
            int good = __builtin_popcount(S & a);
            int v = good - (k - good);                      // 第一轮看到的总收益
            for (int i = 0; i < n; ++i) sum[v + n][i] += (a >> i & 1) ? 1 : -1;
        }
        long total = 0;
        for (auto& row : sum)
            for (int s : row) total += std::max(0, s);      // 组内平均为正才按
        double val = double(total) / cs.size();
        bestK[k] = std::max(bestK[k], val);
        best = std::max(best, val);
    }
    for (int k = 0; k <= n; ++k) std::printf("%d %.6f\n", k, bestK[k]);
    std::printf("best %.6f\n", best);
}
