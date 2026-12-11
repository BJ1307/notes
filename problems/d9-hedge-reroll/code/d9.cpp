// 第 105 题：d9 的矩、对冲比，以及“看完结果按次花 10 重掷”时一个仓位值多少。
// 输入：一行 9 个数，依次是掷出 1..9 时这个仓位的盈亏。输出：期望、标准差、重掷后的价值、保留哪些结果。
#include <cmath>
#include <cstdio>

int main() {
    double ex = 0, ex2 = 0, ex3 = 0;
    for (int x = 1; x <= 9; ++x) ex += x / 9.0, ex2 += x * x / 9.0, ex3 += x * x * x / 9.0;
    double varx = ex2 - ex * ex;                       // Var(X) = 20/3
    double h = (ex3 - ex2 * ex) / varx;                // Cov(X², X) / Var(X) = 10
    std::printf("E[X]=%.4f Var[X]=%.4f E[X^2]=%.4f hedge=%.4f\n", ex, varx, ex2, h);
    double pnl[9], mean = 0;
    for (double& v : pnl)
        if (std::scanf("%lf", &v) != 1) return 1;   // 读不到 9 个数就退出
    for (double v : pnl) mean += v / 9;
    double var = 0;
    for (double v : pnl) var += (v - mean) * (v - mean) / 9;
    double V = mean;                                   // 不动点迭代：V = E[max(盈亏, V − 10)]
    for (int it = 0; it < 200; ++it) {
        double nv = 0;
        for (double v : pnl) nv += std::fmax(v, V - 10) / 9;
        V = nv;
    }
    std::printf("mean=%.4f sd=%.4f reroll_value=%.4f keep:", mean, std::sqrt(var), V);
    for (int x = 1; x <= 9; ++x) if (pnl[x - 1] >= V - 10) std::printf(" %d", x);
    std::printf("\n");
}
