// 三人选数分代币：倒推（第 3 人、第 2 人在一样好的选择里均匀随机挑）。代币 0 到 100，一样近归大的数。
// 输出：每个 a 一行 “a 第1人期望”，最后一行 best 最优的 a 和期望
#include <cstdio>
#include <algorithm>

const int L = 101;

// 三个不同的数 x[0..2]，返回每个人的代币数
void shares(const int x[3], int out[3]) {
    int idx[3] = {0, 1, 2};
    std::sort(idx, idx + 3, [&](int i, int j) { return x[i] < x[j]; });
    int lo = 0;
    for (int k = 0; k < 3; ++k) {
        int i = idx[k];
        int hi = (k < 2) ? (x[i] + x[idx[k + 1]] + 1) / 2 : L;   // 分界 ⌈(x+y)/2⌉
        out[i] = hi - lo;
        lo = hi;
    }
}

int main() {
    double bestV = -1; int bestA = -1;
    for (int a = 0; a < L; ++a) {
        double best2 = -1, sum1 = 0; int cnt2 = 0;
        for (int b = 0; b < L; ++b) {
            if (b == a) continue;
            int best3 = -1; double s1 = 0, s2 = 0; int cnt3 = 0;
            for (int c = 0; c < L; ++c) {
                if (c == a || c == b) continue;
                int x[3] = {a, b, c}, o[3];
                shares(x, o);
                if (o[2] > best3) { best3 = o[2]; s1 = s2 = 0; cnt3 = 0; }
                if (o[2] == best3) { s1 += o[0]; s2 += o[1]; ++cnt3; }
            }
            double u1 = s1 / cnt3, u2 = s2 / cnt3;               // 第 3 人随机挑
            if (u2 > best2 + 1e-12) { best2 = u2; sum1 = u1; cnt2 = 1; }
            else if (u2 > best2 - 1e-12) { sum1 += u1; ++cnt2; }
        }
        double v = sum1 / cnt2;                                   // 第 2 人随机挑
        std::printf("%d %.6f\n", a, v);
        if (v > bestV + 1e-12) { bestV = v; bestA = a; }
    }
    std::printf("best %d %.6f\n", bestA, bestV);
}
