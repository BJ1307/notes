// 第 58 题：OLS 从零实现（C++17，只用标准库）。
// 输入（stdin）：第一行 n p lr steps；之后 n 行，每行 p 个特征（第一列放 1 表示截距）和 1 个 y。
// 输出：正规方程（Cholesky）解、QR（Householder）解、梯度下降 steps 步后的解，以及残差平方和。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;   // 行优先：A[i][j] 是第 i 行第 j 列

// 解正规方程 XᵀX β = Xᵀy：先形成 p×p 的 XᵀX，再做 Cholesky 分解 XᵀX = L·Lᵀ，然后两次三角回代
Vec fit_normal(const Mat& X, const Vec& y) {
    const size_t n = X.size(), p = X[0].size();
    Mat A(p, Vec(p, 0.0));                      // A = XᵀX
    Vec c(p, 0.0);                              // c = Xᵀy
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j) {
            c[j] += X[i][j] * y[i];
            for (size_t k = 0; k < p; ++k) A[j][k] += X[i][j] * X[i][k];
        }
    Mat L(p, Vec(p, 0.0));                      // Cholesky：L 是下三角，对角线为正
    for (size_t j = 0; j < p; ++j) {
        double s = A[j][j];
        for (size_t k = 0; k < j; ++k) s -= L[j][k] * L[j][k];
        L[j][j] = std::sqrt(s);                 // XᵀX 正定（X 满秩）时 s > 0
        for (size_t i = j + 1; i < p; ++i) {
            double t = A[i][j];
            for (size_t k = 0; k < j; ++k) t -= L[i][k] * L[j][k];
            L[i][j] = t / L[j][j];
        }
    }
    Vec z(p), b(p);
    for (size_t i = 0; i < p; ++i) {            // 前代：L z = c
        double s = c[i];
        for (size_t k = 0; k < i; ++k) s -= L[i][k] * z[k];
        z[i] = s / L[i][i];
    }
    for (size_t i = p; i-- > 0;) {              // 回代：Lᵀ β = z
        double s = z[i];
        for (size_t k = i + 1; k < p; ++k) s -= L[k][i] * b[k];
        b[i] = s / L[i][i];
    }
    return b;
}

// QR（Householder）：把 X 一列一列"反射"成上三角 R，同时对 y 做同样的反射得到 Qᵀy，再解 R β = (Qᵀy) 的前 p 行
Vec fit_qr(Mat X, Vec y) {
    const size_t n = X.size(), p = X[0].size();
    for (size_t j = 0; j < p; ++j) {
        double norm = 0.0;
        for (size_t i = j; i < n; ++i) norm += X[i][j] * X[i][j];
        norm = std::sqrt(norm);
        const double alpha = X[j][j] > 0 ? -norm : norm;  // 选和对角元反号，避免相减抵消
        Vec v(n, 0.0);                                    // 反射向量 v = x − α e₁（只在第 j 行及以下非零）
        for (size_t i = j; i < n; ++i) v[i] = X[i][j];
        v[j] -= alpha;
        double vv = 0.0;
        for (size_t i = j; i < n; ++i) vv += v[i] * v[i];
        if (vv == 0.0) continue;                          // 这一列已经是想要的形状
        for (size_t k = j; k < p; ++k) {                  // 对第 j..p−1 列做 H = I − 2vvᵀ/(vᵀv)
            double d = 0.0;
            for (size_t i = j; i < n; ++i) d += v[i] * X[i][k];
            const double f = 2.0 * d / vv;
            for (size_t i = j; i < n; ++i) X[i][k] -= f * v[i];
        }
        double d = 0.0;                                   // 对 y 做同样的反射
        for (size_t i = j; i < n; ++i) d += v[i] * y[i];
        const double f = 2.0 * d / vv;
        for (size_t i = j; i < n; ++i) y[i] -= f * v[i];
    }
    Vec b(p);
    for (size_t i = p; i-- > 0;) {                        // R 是 X 现在的左上 p×p 上三角
        double s = y[i];
        for (size_t k = i + 1; k < p; ++k) s -= X[i][k] * b[k];
        b[i] = s / X[i][i];
    }
    return b;
}

// 损失函数：残差平方和
double sse(const Mat& X, const Vec& y, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < X.size(); ++i) {
        double r = y[i];
        for (size_t j = 0; j < b.size(); ++j) r -= X[i][j] * b[j];
        s += r * r;
    }
    return s;
}

// 梯度下降：β ← β − lr · (−2/n) Xᵀ(y − Xβ)，从 0 出发
Vec gradient_descent(const Mat& X, const Vec& y, double lr, int steps) {
    const size_t n = X.size(), p = X[0].size();
    Vec b(p, 0.0), r(n);
    for (int s = 0; s < steps; ++s) {
        for (size_t i = 0; i < n; ++i) {                  // 先算残差 r = y − Xβ
            r[i] = y[i];
            for (size_t j = 0; j < p; ++j) r[i] -= X[i][j] * b[j];
        }
        Vec g(p, 0.0);
        for (size_t j = 0; j < p; ++j) {
            for (size_t i = 0; i < n; ++i) g[j] += X[i][j] * r[i];
            g[j] *= -2.0 / static_cast<double>(n);        // 平均损失的梯度
        }
        for (size_t j = 0; j < p; ++j) b[j] -= lr * g[j];
    }
    return b;
}

void print(const char* name, const Vec& b) {
    std::printf("%s", name);
    for (double v : b) std::printf(" %.10f", std::fabs(v) < 5e-11 ? 0.0 : v);  // 避免打印 -0.0000000000
    std::printf("\n");
}

int main() {
    size_t n, p;
    double lr;
    int steps;
    if (!(std::cin >> n >> p >> lr >> steps)) return 1;
    Mat X(n, Vec(p));
    Vec y(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j) std::cin >> X[i][j];
        std::cin >> y[i];
    }
    const Vec bn = fit_normal(X, y), bq = fit_qr(X, y), bg = gradient_descent(X, y, lr, steps);
    print("normal", bn);
    print("qr", bq);
    print("gd", bg);
    std::printf("sse %.10f\n", sse(X, y, bq));
    return 0;
}
