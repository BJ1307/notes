// 五人 app：用 k 面骰子（k = app 上的人数）模拟三种做法，数每人被选中的频率和平均用几次。
//   grid  ：7 人，先 3 人再 5 人，15 格里剩 1 格重来（期望 15/7）
//   async ：7 人，不同分支用不同人数（期望 824/399）
//   seventy：70 人，第一次 59 人，第二次 2 / 5 / 7 人（正好两次）
// 用法：./app MODE TRIALS SEED   输出：最大的 |频率 × n − 1|、平均次数
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

std::mt19937_64 rng;
long long uses = 0;
int roll(int k) { ++uses; return (int)(rng() % (unsigned long long)k); }  // 一次 app：0..k-1 均匀（k ≤ 59，取模偏差可忽略）

int grid7() {
    while (true) {
        int cell = roll(3) * 5 + roll(5);       // 0..14
        if (cell < 14) return cell / 2;         // 每人 2 格
    }                                           // 第 15 格重来
}

int async7() {
    while (true) {
        int a = roll(5);
        if (a <= 2) return 2 * a + roll(2);     // 分支 1–3：2 人，给 0–5 号各一个 1/10
        int b = roll(5);
        if (a == 3) return b;                   // 分支 4：5 人，0–4 号各一个 1/25
        if (b == 0) return 5;                   // 分支 5：5 号、6 号 ×3、R
        if (b <= 3) return 6;
        int c = roll(4);                        // R：4 人
        if (c <= 1) return 6;                   // 两格给 6 号
        int d = roll(4);
        if (c == 2) return d == 0 ? 6 : d - 1;  // 6、0、1、2
        if (d <= 2) return 3 + d;               // 3、4、5
        // 最后一格：从头再来
    }
}

int seventy() {
    int a = roll(59);
    if (a < 35) return 2 * a + roll(2);                  // 35 个分支 × 2 人
    if (a < 49) return 5 * (a - 35) + roll(5);           // 14 个分支 × 5 人
    return 7 * (a - 49) + roll(7);                       // 10 个分支 × 7 人
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "grid";
    long long trials = argc > 2 ? std::atoll(argv[2]) : 1000000;
    rng.seed(argc > 3 ? std::atoll(argv[3]) : 1);
    int n = std::strcmp(mode, "seventy") == 0 ? 70 : 7;
    std::vector<long long> cnt(n, 0);
    for (long long t = 0; t < trials; ++t) {
        int w = std::strcmp(mode, "grid") == 0 ? grid7() : std::strcmp(mode, "async") == 0 ? async7() : seventy();
        ++cnt[w];
    }
    double worst = 0;
    for (int j = 0; j < n; ++j) worst = std::fmax(worst, std::fabs(cnt[j] * (double)n / trials - 1));
    std::printf("%.6f %.6f\n", worst, uses / (double)trials);
    return 0;
}
