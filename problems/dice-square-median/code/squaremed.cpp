// 枚举 k 颗骰子的所有结果（6^k 种），算中位数平方的期望；同时输出一颗平方、两颗乘积。
// 用法：squaremed k1 k2 ...   每个 k 输出一行 "med k E[M^2] Var(M)"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    double sq = 0, pr = 0;
    for (int x = 1; x <= 6; ++x) {
        sq += x * x / 6.0;                                   // 一颗骰子的平方
        for (int y = 1; y <= 6; ++y) pr += x * y / 36.0;     // 两颗的乘积
    }
    std::printf("sq %.10f\nprod %.10f\n", sq, pr);
    for (int a = 1; a < argc; ++a) {
        int k = std::atoi(argv[a]);
        long total = 1;
        for (int i = 0; i < k; ++i) total *= 6;
        std::vector<int> r(k);
        double s1 = 0, s2 = 0;
        for (long code = 0; code < total; ++code) {          // 把 code 看成 k 位六进制数
            long c = code;
            for (int i = 0; i < k; ++i) { r[i] = int(c % 6) + 1; c /= 6; }
            std::nth_element(r.begin(), r.begin() + k / 2, r.end());
            int m = r[k / 2];                                 // 中位数
            s1 += m; s2 += double(m) * m;
        }
        s1 /= total; s2 /= total;
        std::printf("med %d %.10f %.10f\n", k, s2, s2 - s1 * s1);
    }
}
