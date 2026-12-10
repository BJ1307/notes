// 第 38 题：读入若干组点，输出每组的 R²、合并后的 R²，以及合并方差/协方差的"组内 + 组间"分解
// 输入：G，然后每组：n_g 和 n_g 行 "x y"。

#include <cstdio>
#include <iostream>
#include <vector>

struct Moments {               // 一组点的个数、均值、（除以 n 的）方差和协方差
    double n = 0, mx = 0, my = 0, vxx = 0, vyy = 0, vxy = 0;
};

Moments moments(const std::vector<double>& x, const std::vector<double>& y) {
    Moments m;
    m.n = static_cast<double>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) { m.mx += x[i]; m.my += y[i]; }
    m.mx /= m.n; m.my /= m.n;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double dx = x[i] - m.mx, dy = y[i] - m.my;
        m.vxx += dx * dx; m.vyy += dy * dy; m.vxy += dx * dy;
    }
    m.vxx /= m.n; m.vyy /= m.n; m.vxy /= m.n;
    return m;
}

double r2(const Moments& m) { return m.vxy * m.vxy / (m.vxx * m.vyy); }   // 一元带截距：R² = 相关系数²

int main() {
    int G;
    std::cin >> G;
    std::vector<Moments> ms;
    std::vector<double> X, Y;
    for (int g = 0; g < G; ++g) {
        int n;
        std::cin >> n;
        std::vector<double> x(n), y(n);
        for (int i = 0; i < n; ++i) std::cin >> x[i] >> y[i];
        ms.push_back(moments(x, y));
        X.insert(X.end(), x.begin(), x.end());           // 合并
        Y.insert(Y.end(), y.begin(), y.end());
        std::printf("group %d: n=%d R2=%.6f\n", g, n, r2(ms.back()));
    }
    const Moments all = moments(X, Y);
    double W[3] = {0, 0, 0}, B[3] = {0, 0, 0};          // 组内、组间：xx, yy, xy
    for (const Moments& m : ms) {
        const double w = m.n / all.n, dx = m.mx - all.mx, dy = m.my - all.my;
        W[0] += w * m.vxx; W[1] += w * m.vyy; W[2] += w * m.vxy;
        B[0] += w * dx * dx; B[1] += w * dy * dy; B[2] += w * dx * dy;
    }
    std::printf("pooled R2=%.6f\n", r2(all));
    std::printf("Var(x)=%.6f = within %.6f + between %.6f\n", all.vxx, W[0], B[0]);
    std::printf("Var(y)=%.6f = within %.6f + between %.6f\n", all.vyy, W[1], B[1]);
    std::printf("Cov(x,y)=%.6f = within %.6f + between %.6f\n", all.vxy, W[2], B[2]);
    return 0;
}
