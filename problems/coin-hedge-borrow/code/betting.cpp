// 公平硬币上的两个赌注 + 分档借钱：不用公式，直接穷举“借多少、正面押多少”（反面押剩下的全部现金），
// 分别找 Kelly（期望对数财富最大）和风险中性（期望财富最大、但两种结果下都要还得起）的最优。
#include <cmath>
#include <cstdio>

const double W = 100, B1 = 1.5, B2 = 0.8;                  // 自己的钱；正面、反面每 1 块的净赢

double interest(double B) {                                // 第 i 个 100 块利率 i%
    double tot = 0, left = B;
    for (int i = 1; left > 1e-12; ++i) {
        double x = left < 100 ? left : 100;
        tot += x * i / 100.0;
        left -= x;
    }
    return tot;
}

int main() {
    for (int rule = 0; rule < 2; ++rule) {                 // 0: Kelly，1: 风险中性
        double best = -1e300, bB = 0, bh = 0, bH = 0, bT = 0;
        for (double B = 0; B <= 1000; B += 10) {
            double debt = B + interest(B), cash = W + B;
            for (int i = 0; i <= 20000; ++i) {
                double h = cash * i / 20000.0, t = cash - h; // 押光所有现金
                double H = h * (1 + B1) - debt;             // 正面：拿回正面的本金和奖金，还债
                double T = t * (1 + B2) - debt;             // 反面
                double v;
                if (rule == 0) v = (H > 0 && T > 0) ? 0.5 * std::log(H) + 0.5 * std::log(T) : -1e300;
                else v = (H >= -1e-9 && T >= -1e-9) ? 0.5 * H + 0.5 * T : -1e300;
                if (v > best) { best = v; bB = B; bh = h; bH = H; bT = T; }
            }
        }
        std::printf("%s 借 %.0f 正面押 %.2f 反面押 %.2f 正面结果 %.2f 反面结果 %.2f\n",
                    rule == 0 ? "Kelly" : "风险中性", bB, bh, W + bB - bh, bH, bT);
    }
}
