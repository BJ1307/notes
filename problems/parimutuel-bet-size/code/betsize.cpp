// 第 102 题：同样 3:7 比例、不同深度的奖池里押 x 在 A 上（真实胜率 p），输出押完后的价格和期望净收益。
// 用法：./betsize p x1 x2 ...（深度 k = 1、10 两个市场）
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

int main(int argc, char** argv) {
    double p = std::atof(argv[1]);
    std::printf("%6s %10s %10s %10s %10s\n", "x", "q(3/7)", "EV(3/7)", "q(30/70)", "EV(30/70)");
    for (int i = 2; i < argc; ++i) {
        double x = std::atof(argv[i]);
        std::printf("%6.2f", x);
        for (double k : {1.0, 10.0}) {
            double a = 3 * k, b = 7 * k;
            double q = (a + x) / (a + b + x);     // 押完以后自己的价格
            double ev = x * (p / q - 1);          // 金额 × (胜率 / 价格 − 1)
            std::printf(" %10.4f %10.4f", q, ev);
        }
        std::printf("\n");
    }
}
