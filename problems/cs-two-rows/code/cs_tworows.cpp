// 第 332 题：列出全部 13×12×11×10×9×8 种发牌，按 (a1, b1) 分组求面试官的估值，
// 算出三个合约的均值、他和你的估值差 E|θ − m|，以及强制 / 可选成交在不同宽度下你的期望盈亏。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    // 每个合约按 (a1, b1) 分组的和与个数
    std::vector<double> sum[3], cnt(14 * 14, 0.0);
    for (auto& s : sum) s.assign(14 * 14, 0.0);
    double tot[3] = {0, 0, 0}; long n = 0;
    std::vector<int> used(14, 0);
    int c[6];
    // 六层循环 = 有序地发 6 张不重复的牌
    for (c[0] = 1; c[0] <= 13; ++c[0]) { used[c[0]] = 1;
    for (c[1] = 1; c[1] <= 13; ++c[1]) { if (used[c[1]]) continue; used[c[1]] = 1;
    for (c[2] = 1; c[2] <= 13; ++c[2]) { if (used[c[2]]) continue; used[c[2]] = 1;
    for (c[3] = 1; c[3] <= 13; ++c[3]) { if (used[c[3]]) continue; used[c[3]] = 1;
    for (c[4] = 1; c[4] <= 13; ++c[4]) { if (used[c[4]]) continue; used[c[4]] = 1;
    for (c[5] = 1; c[5] <= 13; ++c[5]) { if (used[c[5]]) continue;
        int sA = c[0] + c[1] + c[2], sB = c[3] + c[4] + c[5];
        double x[3] = {double(sA + sB), double(std::max(sA, sB)), sA > sB ? 100.0 : 0.0};
        int k = c[0] * 14 + c[3];                      // 面试官看到 a1、b1
        for (int j = 0; j < 3; ++j) { sum[j][k] += x[j]; tot[j] += x[j]; }
        cnt[k] += 1; ++n;
    }
    used[c[4]] = 0; } used[c[3]] = 0; } used[c[2]] = 0; } used[c[1]] = 0; } used[c[0]] = 0; }
    const char* name[3] = {"和", "最大", "二元"};
    for (int j = 0; j < 3; ++j) {
        double m = tot[j] / n, ea = 0;                 // m：你的估值（无条件均值）
        for (int k = 0; k < 14 * 14; ++k)
            if (cnt[k] > 0) ea += cnt[k] * std::fabs(sum[j][k] / cnt[k] - m);
        ea /= n;                                        // E|θ − m|
        std::printf("%s：均值 %.3f  E|θ−m| %.3f  ", name[j], m, ea);
        for (int w = 2; w <= 8; w += 2) {
            double opt = 0;                             // 可选成交：只有 |θ − m| > w/2 时他才交易
            for (int k = 0; k < 14 * 14; ++k)
                if (cnt[k] > 0) opt -= cnt[k] * std::max(0.0, std::fabs(sum[j][k] / cnt[k] - m) - w / 2.0);
            std::printf(" w=%d 强制 %+.2f 可选 %+.2f |", w, w / 2.0 - ea, opt / n);
        }
        std::printf("\n");
    }
    std::printf("发牌总数 %ld\n", n);
}
