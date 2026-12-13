// 面条打结的模拟：随机配对端点，数圈数。
// 用法：noodles n 次数    输出 "n 平均圈数 公式"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    int n = std::atoi(argv[1]);
    long T = std::atol(argv[2]);
    std::mt19937_64 rng(9);
    double total = 0;
    for (long t = 0; t < T; ++t) {
        int k = n, loops = 0;                                // 还剩 k 根（串）
        while (k > 0) {
            std::uniform_int_distribution<int> pick(1, 2 * k - 1);
            if (pick(rng) == 1) ++loops;                     // 挑中自己的另一端：成圈
            --k;                                             // 不管成不成圈，根数都少一
        }
        total += loops;
    }
    double formula = 0;
    for (int j = 1; j <= n; ++j) formula += 1.0 / (2 * j - 1);
    std::printf("%d %.5f %.5f\n", n, total / T, formula);
}
