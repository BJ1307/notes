// 第 104 题：市场 1（A 3、B 7）押 A 共 x，市场 2（A 6、B 4）押 B 共 y。
// 每行读入 x y，输出 A 赢、B 赢两种结局的净收益和较差的那个；最后输出保底收益最大的 (x, y)。
#include <cmath>
#include <cstdio>

static double pa(double x, double y) { return x * 7 / (3 + x) - y; }   // A 赢：市场 1 分走 B 池的份额，市场 2 输 y
static double pb(double x, double y) { return y * 6 / (4 + y) - x; }   // B 赢：市场 2 分走 A 池的份额，市场 1 输 x

int main() {
    double x, y;
    std::printf("%10s %10s %12s %12s %12s\n", "x", "y", "A wins", "B wins", "worst");
    while (std::scanf("%lf %lf", &x, &y) == 2)
        std::printf("%10.2f %10.2f %12.6f %12.6f %12.6f\n", x, y, pa(x, y), pb(x, y), std::fmin(pa(x, y), pb(x, y)));
    const double k = std::sqrt(3.0 * 7 * 4 * 6);       // 边际价格之和为 1：(3 + x)(4 + y) = sqrt(504)
    double lo = 0, hi = k / 4 - 3;
    for (int it = 0; it < 200; ++it) {                 // 沿这条曲线二分，让两种结局一样好
        x = (lo + hi) / 2, y = k / (3 + x) - 4;
        (pa(x, y) < pb(x, y) ? lo : hi) = x;
    }
    x = (lo + hi) / 2, y = k / (3 + x) - 4;
    std::printf("maxmin: x = %.6f, y = %.6f, guaranteed = %.6f\n", x, y, pa(x, y));
}
