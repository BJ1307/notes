// 电梯停几次：枚举 k 个人的所有选法（2 到 n 楼均匀），数你家 f 楼之前停的不同楼层数，求平均；再和公式比。
// 用法：elevator n f k    输出：brute 期望 / formula 期望
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 6, f = argc > 2 ? std::atoi(argv[2]) : 5, k = argc > 3 ? std::atoi(argv[3]) : 2;
    int m = n - 1;                                         // 可选的楼层数（2 到 n）
    long total = 1;
    for (int i = 0; i < k; ++i) total *= m;
    long sumStops = 0;
    std::vector<int> pick(k);
    for (long code = 0; code < total; ++code) {            // 把 code 看成 k 位的 m 进制数，每一位是一个人的选择
        long c = code;
        std::vector<bool> used(n + 1, false);
        for (int i = 0; i < k; ++i) { pick[i] = 2 + c % m; c /= m; used[pick[i]] = true; }
        for (int j = 2; j < f; ++j) sumStops += used[j];   // 你家之前停的不同楼层
    }
    std::printf("brute %.10f\n", double(sumStops) / total);
    std::printf("formula %.10f\n", (f - 2) * (1 - std::pow(1 - 1.0 / m, k)));
}
