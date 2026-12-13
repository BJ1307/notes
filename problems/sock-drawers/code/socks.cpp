// 三双袜子：枚举 6 只袜子的全部 720 种抽取顺序，算“前 x 只里同色对的期望个数”，核对 x(x−1)/10。
#include <algorithm>
#include <cstdio>

int main(int, char**) {
    int c[6] = {0, 0, 1, 1, 2, 2};                       // 三种颜色各 2 只
    int idx[6] = {0, 1, 2, 3, 4, 5};
    double sum[7] = {0};
    int perms = 0;
    do {
        ++perms;
        for (int x = 0; x <= 6; ++x) {
            int cnt[3] = {0, 0, 0};
            for (int i = 0; i < x; ++i) ++cnt[c[idx[i]]];
            for (int k = 0; k < 3; ++k) if (cnt[k] == 2) sum[x] += 1;   // 两只都抽到：一对
        }
    } while (std::next_permutation(idx, idx + 6));
    for (int x = 0; x <= 6; ++x) std::printf("%d %.6f %.6f\n", x, sum[x] / perms, x * (x - 1) / 10.0);
}
