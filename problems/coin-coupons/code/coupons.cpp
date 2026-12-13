// 五枚硬币和重抛券：枚举所有提前分配，动态规划算灵活使用的价值。
// 用法：coupons K    输出：提前分配的最优（各硬币张数和增加值）、灵活使用 1..K 张的增加值
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <algorithm>

const int G[5] = {9, 7, 5, 3, 1};                  // 每枚硬币高面减低面
std::map<std::pair<int, int>, double> memo;

double flex(int low, int k) {                      // low：还是低面的硬币集合（位掩码）；k：剩几张券
    if (k == 0 || low == 0) return 0;
    auto key = std::make_pair(low, k);
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    double best = 0;
    for (int i = 0; i < 5; ++i)
        if (low >> i & 1) {                         // 重抛第 i 枚：一半变高（赚 G[i]），一半还是低
            double v = 0.5 * (G[i] + flex(low & ~(1 << i), k - 1)) + 0.5 * flex(low, k - 1);
            best = std::max(best, v);
        }
    return memo[key] = best;
}

int main(int argc, char** argv) {
    int K = argc > 1 ? std::atoi(argv[1]) : 8;
    double bestAdv = -1; int ba[5] = {0, 0, 0, 0, 0};
    for (int a = 0; a <= 5; ++a) for (int b = 0; a + b <= 5; ++b) for (int c = 0; a + b + c <= 5; ++c)
        for (int d = 0; a + b + c + d <= 5; ++d) {
            int e = 5 - a - b - c - d, n[5] = {a, b, c, d, e};
            double v = 0;
            for (int i = 0; i < 5; ++i) v += G[i] * (0.5 - 1.0 / (1 << (n[i] + 1)));
            if (v > bestAdv + 1e-12) { bestAdv = v; std::copy(n, n + 5, ba); }
        }
    std::printf("advance %d %d %d %d %d %.6f\n", ba[0], ba[1], ba[2], ba[3], ba[4], bestAdv);
    for (int k = 1; k <= K; ++k) {
        double tot = 0;
        for (int low = 0; low < 32; ++low) tot += flex(low, k);
        std::printf("flex %d %.6f\n", k, tot / 32);
    }
}
