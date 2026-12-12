// 三个字母加一个空格、每键 1/4，长度 10：枚举全部 4^10 个字符串，数单词，按条件求平均。
// 输出：全部的平均；第 1 位是字母 / 空格；第 1、2 位为 LL、LS、SS、SL；第 5 位是字母。
#include <cstdio>

int main() {
    const int n = 10, total = 1 << (2 * n);
    double sum[9] = {0}; long long cnt[9] = {0};
    for (int code = 0; code < total; ++code) {
        int c[n];
        for (int i = 0; i < n; ++i) c[i] = (code >> (2 * i)) & 3;          // 0 = 空格，1..3 = 字母
        int w = 0;
        for (int i = 0; i < n; ++i) if (c[i] && (i == 0 || !c[i - 1])) ++w;
        bool L1 = c[0], L2 = c[1], L5 = c[4];
        bool conds[9] = {true, L1, !L1, L1 && L2, L1 && !L2, !L1 && !L2, !L1 && L2, L5, false};
        for (int k = 0; k < 8; ++k) if (conds[k]) { sum[k] += w; cnt[k]++; }
    }
    const char* names[8] = {"all", "L1", "S1", "LL", "LS", "SS", "SL", "L5"};
    for (int k = 0; k < 8; ++k) std::printf("%s %.10f\n", names[k], sum[k] / cnt[k]);
    return 0;
}
