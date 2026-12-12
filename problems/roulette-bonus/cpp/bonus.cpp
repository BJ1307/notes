// 轮盘奖金：状态 (钱, 已下注)，以 50 块为单位，求最优的期望取出额（和 code/bonus.py 的 dp 同一个递推）。
// 用法：./bonus GAME（1 = 红黑，2 = 单个号码）
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    int game = argc > 1 ? std::atoi(argv[1]) : 1;
    double p = game == 1 ? 9.0 / 20 : 1.0 / 20;
    int kk = game == 1 ? 2 : 33;                       // 赔率的 2 倍（1 → 2，16.5 → 33）
    const int unit = 50, W0 = 1200 / unit, R = 2000 / unit;
    int WMAX2 = 2 * (W0 * (kk / 2 + 2) * 2);          // 钱的 2 倍的上限（和 Python 的 wmax 一样，足够大）
    // V[s][w2]：已下注 s 个单位、钱是 w2/2 个单位时的最优值；s 从大往小算
    std::vector<std::vector<double>> V(R + W0 + 2, std::vector<double>(WMAX2 + 1, 0));
    for (int s = R + W0 + 1; s >= 0; --s)
        for (int w2 = 0; w2 <= WMAX2; ++w2) {
            if (s >= R) { V[s][w2] = w2 / 2.0 * unit; continue; }
            if (w2 <= 0) { V[s][w2] = 0; continue; }
            double best = 0;
            for (int b = 1; 2 * b <= w2; ++b) {
                int up = std::min(w2 + b * kk, WMAX2), s2 = std::min(s + b, R + W0 + 1);
                best = std::max(best, p * V[s2][up] + (1 - p) * V[s2][w2 - 2 * b]);
            }
            V[s][w2] = best;
        }
    std::printf("value %.6f\n", V[0][2 * W0]);
    return 0;
}
