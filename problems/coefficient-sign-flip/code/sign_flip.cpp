// 第 40 题：短回归（只有 X1）和长回归（X1、X2）的系数，验证遗漏变量公式 b1_short = b1_long + b2_long·δ
// 输入：n，然后 n 行 "x1 x2 y"。全部用中心化后的平方和、交叉积，闭式解，不用矩阵库。

#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    int n;
    std::cin >> n;
    std::vector<double> x1(n), x2(n), y(n);
    double m1 = 0, m2 = 0, my = 0;
    for (int i = 0; i < n; ++i) { std::cin >> x1[i] >> x2[i] >> y[i]; m1 += x1[i]; m2 += x2[i]; my += y[i]; }
    m1 /= n; m2 /= n; my /= n;                         // 截距不用单独算：先中心化
    double s11 = 0, s22 = 0, s12 = 0, s1y = 0, s2y = 0;
    for (int i = 0; i < n; ++i) {
        const double a = x1[i] - m1, b = x2[i] - m2, c = y[i] - my;
        s11 += a * a; s22 += b * b; s12 += a * b; s1y += a * c; s2y += b * c;
    }
    const double b_short = s1y / s11;                  // 只用 X1：Cov(X1, y) / Var(X1)
    const double det = s11 * s22 - s12 * s12;          // 用 X1、X2：解 2×2 正规方程
    const double b1_long = (s22 * s1y - s12 * s2y) / det;
    const double b2_long = (s11 * s2y - s12 * s1y) / det;
    const double delta = s12 / s11;                    // X2 对 X1 回归的斜率
    std::printf("b1_short=%.6f b1_long=%.6f b2_long=%.6f delta=%.6f\n", b_short, b1_long, b2_long, delta);
    std::printf("b1_long + b2_long*delta=%.6f (equals b1_short)\n", b1_long + b2_long * delta);
    std::printf("sign flipped: %s\n", (b_short > 0) != (b1_long > 0) ? "yes" : "no");
    return 0;
}
