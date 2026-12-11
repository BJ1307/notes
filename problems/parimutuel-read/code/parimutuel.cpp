// 第 101 题：读奖池。每行输入 a b p（A 池、B 池、A 的真实胜率），输出隐含胜率、两边小注的每美元期望、该押哪边、
// 只往 A 加钱让隐含胜率等于 p 要加多少（如果需要往 B 加，就是负数）。
#include <cstdio>

int main() {
    double a, b, p;
    std::printf("%6s %6s %6s %8s %10s %10s %6s %8s\n", "a", "b", "p", "q", "edgeA", "edgeB", "side", "addToA");
    while (std::scanf("%lf %lf %lf", &a, &b, &p) == 3) {
        double T = a + b;
        double q = a / T;                       // 隐含胜率：A 池占总池的比例
        double edgeA = p * T / a - 1;           // 押一点点 A：每美元 p × (T/a) − 1
        double edgeB = (1 - p) * T / b - 1;     // 押一点点 B
        const char* side = edgeA > 0 ? "A" : (edgeB > 0 ? "B" : "none");
        double add = (p * T - a) / (1 - p);     // (a + y)/(T + y) = p 解出 y
        std::printf("%6.1f %6.1f %6.2f %8.4f %10.4f %10.4f %6s %8.4f\n", a, b, p, q, edgeA, edgeB, side, add);
    }
}
