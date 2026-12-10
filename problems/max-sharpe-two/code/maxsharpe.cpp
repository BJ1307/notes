// 第 30 题：两个已知 Sharpe 的资产，组合的最大 Sharpe（C++ 版，和 maxsharpe.py 一致）。
// 输入：每行三个数 S1 S2 rho。
// 输出：每行 闭式解 S*、IR、最优风险仓位 x1 x2（绝对值之和为 1）、不许做空时的 S*、暴力搜索的 S*。
#include <cmath>
#include <cstdio>
using namespace std;

// 闭式解：S*² = (S1² + S2² − 2ρ·S1·S2) / (1 − ρ²)
double max_sharpe_two(double s1, double s2, double rho) {
    return sqrt((s1 * s1 + s2 * s2 - 2 * rho * s1 * s2) / (1 - rho * rho));
}

// 风险仓位 (x1, x2) = (cos θ, sin θ) 时的组合 Sharpe
double sharpe_of_mix(double th, double s1, double s2, double rho) {
    double x1 = cos(th), x2 = sin(th);
    return (x1 * s1 + x2 * s2) / sqrt(x1 * x1 + x2 * x2 + 2 * rho * x1 * x2);
}

int main() {
    const double PI = acos(-1.0);
    double s1, s2, rho;
    while (scanf("%lf %lf %lf", &s1, &s2, &rho) == 3) {
        double best = max_sharpe_two(s1, s2, rho);
        double ir = (s2 - rho * s1) / sqrt(1 - rho * rho);          // 资产 2 去掉和资产 1 相关部分后的 Sharpe
        double x1 = s1 - rho * s2, x2 = s2 - rho * s1;               // x ∝ R⁻¹s（公共因子 1/(1−ρ²) 不影响方向，省掉）
        double norm = fabs(x1) + fabs(x2);
        double lo;                                                   // 不许做空：无约束解要做空谁，就只买另一个
        if (s2 < rho * s1) lo = s1;
        else if (s1 < rho * s2) lo = s2;
        else lo = best;
        double grid = -1e300;                                        // 暴力搜索：方向角扫一整圈
        const int n = 200000;
        for (int k = 0; k <= n; ++k) {
            double v = sharpe_of_mix(2 * PI * k / n, s1, s2, rho);
            if (v > grid) grid = v;
        }
        printf("%.12g %.12g %.12g %.12g %.12g %.12g\n", best, ir, x1 / norm, x2 / norm, lo, grid);
    }
    return 0;
}
