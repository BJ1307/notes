// 第 340 题：数值核对 corr(x, w) 的范围。
// 对很多组 (a, b)，在 c ∈ [−1, 1] 上细扫，留下让 3×3 相关矩阵半正定的 c
// （3×3 对称矩阵半正定 ⇔ 所有主子式 ≥ 0：对角 1、三个 1 − ρ²、行列式），
// 和公式 a·b ± √((1 − a²)(1 − b²)) 比较，报告最大误差。
#include <algorithm>
#include <cmath>
#include <cstdio>

int main() {
    const int G = 400000;                         // c 的扫描点数
    double worst = 0;
    int pairs = 0;
    for (double a = -0.95; a <= 0.951; a += 0.05)
        for (double b = -0.95; b <= 0.951; b += 0.05) {
            double lo = 2, hi = -2;
            for (int i = 0; i <= G; ++i) {
                double c = -1 + 2.0 * i / G;
                double det = 1 - a * a - b * b - c * c + 2 * a * b * c;   // 行列式
                if (det >= -1e-12) { lo = std::min(lo, c); hi = std::max(hi, c); }
            }
            double s = std::sqrt((1 - a * a) * (1 - b * b));
            worst = std::max(worst, std::max(std::fabs(lo - (a * b - s)), std::fabs(hi - (a * b + s))));
            ++pairs;
        }
    std::printf("检查了 %d 组 (a, b)，扫描结果和公式的最大差 %.2e（扫描步长 %.1e）\n", pairs, worst, 2.0 / G);
    double a = 0.9, b = 0.9, s = std::sqrt((1 - a * a) * (1 - b * b));
    std::printf("a = b = 0.9：corr(x, w) ∈ [%.4f, %.4f]\n", a * b - s, a * b + s);
}
