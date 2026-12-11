// 第 103 题：3 对 7、五五开。最优金额、新来的人和已经押了 x 的人各自的边际期望。
// 输入：每行一个“已经押在 A 上的知情资金 x”，输出两种人的边际期望和新人的最优金额。
#include <cmath>
#include <cstdio>

int main() {
    const double a = 3, b = 7, p = 0.5;
    const double fair = p * b / (1 - p);                    // 价格等于真实胜率时的 A 池：7
    const double xs = std::sqrt(a * fair) - a;              // 最优 A 池是 a 和 fair 的几何平均
    const double es = std::pow(std::sqrt(p * b) - std::sqrt((1 - p) * a), 2);
    std::printf("x* = %.6f  (sqrt(21) - 3 = %.6f)  E* = %.6f  (5 - sqrt(21) = %.6f)\n", xs, std::sqrt(21.0) - 3, es, 5 - std::sqrt(21.0));
    std::printf("%6s %12s %12s %12s %12s\n", "x", "newcomer", "dilution", "holder", "newcomerBest");
    double x;
    while (std::scanf("%lf", &x) == 1) {
        double pool = a + x;                                 // 现在的 A 池
        double mNew = p * b / pool - (1 - p);                // 新人押一点点：每美元期望
        double dil = p * b * x / (pool * pool);              // 已押 x 的人：自己被稀释的损失
        double best = std::sqrt(pool * fair) - pool;         // 新人的最优金额（把 pool 当成别人的钱）
        std::printf("%6.2f %12.6f %12.6f %12.6f %12.6f\n", x, mNew, dil, mNew - dil, best);
    }
}
