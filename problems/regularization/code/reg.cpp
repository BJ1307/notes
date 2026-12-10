// 第 59 题：Ridge（闭式解）和 Lasso（坐标下降）从零实现，C++17，只用标准库。
// 输入（stdin）：第一行 n p；之后 n 行，每行 p 个特征和 1 个 y；
//              然后一行 "ridge k λ1 … λk"，一行 "lasso k λ1 … λk"。
// 输出：每个 λ 一行系数（对标准化后的特征）。Ridge 目标 ‖y − Zβ‖² + λ‖β‖²；Lasso 目标 (1/2n)‖y − Zβ‖² + λ‖β‖₁。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;   // 行优先

// 每列减均值、除以 sqrt((1/n)Σ(x − x̄)²)；y 减均值。截距不参与惩罚，就等于 ȳ
void standardize(Mat& X, Vec& y) {
    const size_t n = X.size(), p = X[0].size();
    for (size_t j = 0; j < p; ++j) {
        double m = 0.0, s = 0.0;
        for (size_t i = 0; i < n; ++i) m += X[i][j];
        m /= static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) s += (X[i][j] - m) * (X[i][j] - m);
        s = std::sqrt(s / static_cast<double>(n));
        for (size_t i = 0; i < n; ++i) X[i][j] = (X[i][j] - m) / s;
    }
    double my = 0.0;
    for (double v : y) my += v;
    my /= static_cast<double>(n);
    for (double& v : y) v -= my;
}

// Ridge：(ZᵀZ + λI) β = Zᵀy，λ > 0 时矩阵一定正定，用 Cholesky 解
Vec ridge(const Mat& Z, const Vec& y, double lam) {
    const size_t n = Z.size(), p = Z[0].size();
    Mat A(p, Vec(p, 0.0));
    Vec c(p, 0.0);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j) {
            c[j] += Z[i][j] * y[i];
            for (size_t k = 0; k < p; ++k) A[j][k] += Z[i][j] * Z[i][k];
        }
    for (size_t j = 0; j < p; ++j) A[j][j] += lam;           // 只是在对角线上加 λ
    Mat L(p, Vec(p, 0.0));
    for (size_t j = 0; j < p; ++j) {                          // A = L Lᵀ
        double s = A[j][j];
        for (size_t k = 0; k < j; ++k) s -= L[j][k] * L[j][k];
        L[j][j] = std::sqrt(s);
        for (size_t i = j + 1; i < p; ++i) {
            double t = A[i][j];
            for (size_t k = 0; k < j; ++k) t -= L[i][k] * L[j][k];
            L[i][j] = t / L[j][j];
        }
    }
    Vec z(p), b(p);
    for (size_t i = 0; i < p; ++i) {                          // L z = c
        double s = c[i];
        for (size_t k = 0; k < i; ++k) s -= L[i][k] * z[k];
        z[i] = s / L[i][i];
    }
    for (size_t i = p; i-- > 0;) {                            // Lᵀ β = z
        double s = z[i];
        for (size_t k = i + 1; k < p; ++k) s -= L[k][i] * b[k];
        b[i] = s / L[i][i];
    }
    return b;
}

// Lasso 坐标下降：轮流更新每个系数 β_j = S(ρ_j, λ)，ρ_j = (1/n) z_jᵀ(r + z_j β_j)，S 是软阈值
Vec lasso(const Mat& Z, const Vec& y, double lam) {
    const size_t n = Z.size(), p = Z[0].size();
    Vec b(p, 0.0), r = y;                                     // β 从 0 出发，残差 r = y − Zβ = y
    for (int sweep = 0; sweep < 100000; ++sweep) {
        double biggest = 0.0;
        for (size_t j = 0; j < p; ++j) {
            double rho = 0.0;
            for (size_t i = 0; i < n; ++i) rho += Z[i][j] * r[i];
            rho = rho / static_cast<double>(n) + b[j];        // 把自己的贡献加回来
            const double a = std::fabs(rho) - lam;
            const double nb = a > 0.0 ? std::copysign(a, rho) : 0.0;   // 软阈值
            if (nb != b[j]) {
                for (size_t i = 0; i < n; ++i) r[i] -= Z[i][j] * (nb - b[j]);  // 增量更新残差
                biggest = std::fmax(biggest, std::fabs(nb - b[j]));
                b[j] = nb;
            }
        }
        if (biggest < 1e-12) break;                           // 一整轮几乎没动：收敛
    }
    return b;
}

void print(const char* name, double lam, const Vec& b) {
    std::printf("%s %g", name, lam);
    for (double v : b) std::printf(" %.8f", std::fabs(v) < 5e-9 ? 0.0 : v);
    std::printf("\n");
}

int main() {
    size_t n, p;
    if (!(std::cin >> n >> p)) return 1;
    Mat X(n, Vec(p));
    Vec y(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j) std::cin >> X[i][j];
        std::cin >> y[i];
    }
    standardize(X, y);
    std::string kind;
    while (std::cin >> kind) {                                // "ridge k λ…" 或 "lasso k λ…"
        size_t k;
        std::cin >> k;
        for (size_t t = 0; t < k; ++t) {
            double lam;
            std::cin >> lam;
            if (kind == "ridge") print("ridge", lam, ridge(X, y, lam));
            else print("lasso", lam, lasso(X, y, lam));
        }
    }
    return 0;
}
