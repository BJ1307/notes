// 第 35 题：单变量岭回归相对 OLS 的变化，以及两变量的反例
// 读入（标准输入）第一个词是模式：
//   one  n  然后 n 行 "x y"，然后 m 和 m 个 λ：对每个 λ 输出 β_OLS、β_ridge、相对变化、公式 −λ/(v+λ)
//   two  c11 c12 c22 b1 b2 m λ...：已知 C = X^T X / n 和 β_OLS，输出每个 λ 下的 β_ridge 和两个坐标的相对变化

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "one") {
        int n;
        std::cin >> n;
        std::vector<double> x(n), y(n);
        double mx = 0, my = 0;
        for (int i = 0; i < n; ++i) { std::cin >> x[i] >> y[i]; mx += x[i]; my += y[i]; }
        mx /= n; my /= n;                                   // 均值；截距不惩罚 = 先中心化
        double v = 0, c = 0;
        for (int i = 0; i < n; ++i) {
            v += (x[i] - mx) * (x[i] - mx);
            c += (x[i] - mx) * (y[i] - my);
        }
        v /= n; c /= n;                                     // v = Var(x)，c = Cov(x, y)，都除以 n
        const double b_ols = c / v;                         // OLS：令 (1/n)Σ(y−βx)^2 的导数为 0
        int m;
        std::cin >> m;
        std::printf("Var(x)=%.6f Cov(x,y)=%.6f beta_OLS=%.6f\n", v, c, b_ols);
        for (int k = 0; k < m; ++k) {
            double lam;
            std::cin >> lam;
            const double b_r = c / (v + lam);               // 岭回归：(1/n)Σ(y−βx)^2 + λβ^2 的导数为 0
            const double rel = (b_r - b_ols) / b_ols;       // 题目问的相对变化
            std::printf("lambda=%-8g beta_ridge=%.6f relative_change=%.6f formula=%.6f\n",
                        lam, b_r, rel, -lam / (v + lam));
        }
    } else if (mode == "two") {
        double c11, c12, c22, b1, b2;
        int m;
        std::cin >> c11 >> c12 >> c22 >> b1 >> b2 >> m;
        const double r1 = c11 * b1 + c12 * b2;              // C β_O 的两个分量（= X^T y / n）
        const double r2 = c12 * b1 + c22 * b2;
        for (int k = 0; k < m; ++k) {
            double lam;
            std::cin >> lam;
            const double a = c11 + lam, d = c22 + lam, off = c12;   // C + λI = [[a, off], [off, d]]
            const double det = a * d - off * off;
            const double x1 = (d * r1 - off * r2) / det;    // 2×2 线性方程组的克莱姆法则
            const double x2 = (a * r2 - off * r1) / det;
            std::printf("lambda=%-6g beta_ridge=(%.4f, %.4f) relative_change=(%+.4f, %+.4f)\n",
                        lam, x1, x2, (x1 - b1) / b1, (x2 - b2) / b2);
        }
    }
    return 0;
}
