// 带硬币的石头剪刀布：在你的混合策略单纯形上细网格搜索，求“对手最坏反应下你的期望”的最大值。
// 对手正面必须出石头（概率 h），反面出纯策略 j 就够了（他的最优反应总可以是纯策略）。
// 用法：rpscoin h N    输出：value 价值 pR pP pS（N 是网格份数）
#include <cstdio>
#include <cstdlib>
#include <algorithm>

int main(int argc, char** argv) {
    double h = argc > 1 ? std::atof(argv[1]) : 0.5;
    int N = argc > 2 ? std::atoi(argv[2]) : 600;
    const int A[3][3] = {{0, -1, 1}, {1, 0, -1}, {-1, 1, 0}};   // 0 石头 1 布 2 剪刀
    double best = -1e9, bp[3] = {0, 0, 0};
    for (int a = 0; a <= N; ++a)
        for (int b = 0; a + b <= N; ++b) {
            double p[3] = {double(a) / N, double(b) / N, double(N - a - b) / N};
            double worst = 1e9;
            for (int j = 0; j < 3; ++j) {                      // 对手反面出 j
                double v = 0;
                for (int i = 0; i < 3; ++i) v += p[i] * (h * A[i][0] + (1 - h) * A[i][j]);
                worst = std::min(worst, v);
            }
            if (worst > best) { best = worst; bp[0] = p[0]; bp[1] = p[1]; bp[2] = p[2]; }
        }
    std::printf("value %.6f %.4f %.4f %.4f\n", best, bp[0], bp[1], bp[2]);
}
