// 线性回归连环问的 C++ 考场版：OLS、岭回归、VIF、Lasso 循环坐标下降。
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra -o regchain regchain_exam.cpp && ./regchain < data.txt
// 输入：第一行是 n 和 p，之后 n 行，每行 p 个特征和 1 个 y
#include <cmath>
#include <cstdio>
#include <iostream>
#include <utility>
#include <vector>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;                        // 按行存

Vec solve(Mat A, Vec b) {                            // 高斯消元，按列选主元；按值传入，可以就地改
    const std::size_t p = b.size();
    for (std::size_t k = 0; k < p; ++k) {
        std::size_t piv = k;
        for (std::size_t i = k + 1; i < p; ++i)
            if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
        std::swap(A[k], A[piv]);
        std::swap(b[k], b[piv]);
        for (std::size_t i = k + 1; i < p; ++i) {
            const double f = A[i][k] / A[k][k];
            for (std::size_t j = k; j < p; ++j) A[i][j] -= f * A[k][j];
            b[i] -= f * b[k];
        }
    }
    Vec x(p);
    for (std::size_t k = p; k-- > 0;) {              // 回代：k 从 p - 1 倒数到 0
        double s = b[k];
        for (std::size_t j = k + 1; j < p; ++j) s -= A[k][j] * x[j];
        x[k] = s / A[k][k];
    }
    return x;
}

Mat gram(const Mat& X) {                             // X 转置乘 X
    const std::size_t p = X[0].size();
    Mat G(p, Vec(p, 0.0));
    for (const Vec& row : X)
        for (std::size_t a = 0; a < p; ++a)
            for (std::size_t c = 0; c < p; ++c) G[a][c] += row[a] * row[c];
    return G;
}

Vec xty(const Mat& X, const Vec& y) {                // X 转置乘 y
    Vec v(X[0].size(), 0.0);
    for (std::size_t i = 0; i < X.size(); ++i)
        for (std::size_t a = 0; a < v.size(); ++a) v[a] += X[i][a] * y[i];
    return v;
}

Vec ols(const Mat& X, const Vec& y) { return solve(gram(X), xty(X, y)); }

Vec ridge(const Mat& X, const Vec& y, double lam) {
    Mat G = gram(X);
    for (std::size_t a = 0; a < G.size(); ++a) G[a][a] += lam;
    return solve(G, xty(X, y));
}

Vec vif(const Mat& X) {                              // 相关矩阵之逆的对角线
    const std::size_t n = X.size(), p = X[0].size();
    Vec mu(p, 0.0), ss(p, 0.0);
    for (const Vec& r : X)
        for (std::size_t a = 0; a < p; ++a) mu[a] += r[a] / n;
    for (const Vec& r : X)
        for (std::size_t a = 0; a < p; ++a) ss[a] += (r[a] - mu[a]) * (r[a] - mu[a]);
    Mat Z = X;
    for (Vec& r : Z)
        for (std::size_t a = 0; a < p; ++a) r[a] = (r[a] - mu[a]) / std::sqrt(ss[a]);
    const Mat C = gram(Z);                           // 每列中心化、长度变成 1 以后，Z 转置乘 Z 就是相关矩阵
    Vec out(p);
    for (std::size_t a = 0; a < p; ++a) {
        Vec e(p, 0.0);
        e[a] = 1.0;
        out[a] = solve(C, e)[a];                     // 逆矩阵第 a 列的第 a 个元素
    }
    return out;
}

Vec lasso_cd(const Mat& X, const Vec& y, double lam, int sweeps = 500) {
    const std::size_t n = X.size(), p = X[0].size();
    Vec b(p, 0.0), r = y, c(p, 0.0);
    for (const Vec& row : X)
        for (std::size_t j = 0; j < p; ++j) c[j] += row[j] * row[j] / n;
    for (int s = 0; s < sweeps; ++s)
        for (std::size_t j = 0; j < p; ++j) {
            double z = c[j] * b[j];
            for (std::size_t i = 0; i < n; ++i) z += X[i][j] * r[i] / n;
            const double nw = (z > lam ? z - lam : (z < -lam ? z + lam : 0.0)) / c[j];   // 软阈值
            for (std::size_t i = 0; i < n; ++i) r[i] -= X[i][j] * (nw - b[j]);
            b[j] = nw;
        }
    return b;
}

void print(const char* name, const Vec& v) {
    std::printf("%s", name);
    for (double x : v) std::printf(" %.10f", x);
    std::printf("\n");
}

int main() {
    std::size_t n = 0, p = 0;
    std::cin >> n >> p;
    Mat X(n, Vec(p));
    Vec y(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) std::cin >> X[i][j];
        std::cin >> y[i];
    }
    print("ols", ols(X, y));
    print("ridge", ridge(X, y, 10.0));
    print("vif", vif(X));
    print("lasso", lasso_cd(X, y, 0.1));
}
