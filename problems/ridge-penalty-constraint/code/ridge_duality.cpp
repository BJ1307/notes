// 第 36 题：岭回归的惩罚形式和约束形式，用 C++ 从头算一遍
// 输入：n p，然后 n 行（p 个 x 和 1 个 y），然后 k 和 k 个"t 占 t_max 的比例"。
// 输出：t_max；对每个 t：二分找到的 λ、惩罚形式的解、投影梯度下降解约束形式的结果、两者的差、KKT 反推的 λ。
// 只用 <vector> 和 <cmath>：对称矩阵的特征分解用 Jacobi 旋转法，自己写。

#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

// Jacobi 特征分解：对称矩阵 A = V diag(e) Vᵀ。每次选一个最大的非对角元，用一个平面旋转把它变成 0
void jacobi_eigen(Mat A, Vec& e, Mat& V) {
    const int p = static_cast<int>(A.size());
    V.assign(p, Vec(p, 0.0));
    for (int i = 0; i < p; ++i) V[i][i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0;
        for (int i = 0; i < p; ++i)
            for (int j = i + 1; j < p; ++j) off += A[i][j] * A[i][j];
        if (off < 1e-30) break;                         // 非对角元都几乎为 0：已经是对角矩阵
        for (int i = 0; i < p; ++i)
            for (int j = i + 1; j < p; ++j) {
                if (std::fabs(A[i][j]) < 1e-300) continue;
                const double theta = (A[j][j] - A[i][i]) / (2 * A[i][j]);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                const double c = 1 / std::sqrt(t * t + 1), s = t * c;   // 旋转角的 cos、sin
                for (int k = 0; k < p; ++k) {           // A ← Jᵀ A J
                    const double aki = A[k][i], akj = A[k][j];
                    A[k][i] = c * aki - s * akj;
                    A[k][j] = s * aki + c * akj;
                }
                for (int k = 0; k < p; ++k) {
                    const double aik = A[i][k], ajk = A[j][k];
                    A[i][k] = c * aik - s * ajk;
                    A[j][k] = s * aik + c * ajk;
                }
                for (int k = 0; k < p; ++k) {           // V ← V J，累积特征向量
                    const double vki = V[k][i], vkj = V[k][j];
                    V[k][i] = c * vki - s * vkj;
                    V[k][j] = s * vki + c * vkj;
                }
            }
    }
    e.resize(p);
    for (int i = 0; i < p; ++i) e[i] = A[i][i];
}

int main() {
    int n, p;
    std::cin >> n >> p;
    Mat X(n, Vec(p));
    Vec y(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < p; ++j) std::cin >> X[i][j];
        std::cin >> y[i];
    }
    // 中心化：截距不惩罚、不受约束
    for (int j = 0; j < p; ++j) {
        double m = 0;
        for (int i = 0; i < n; ++i) m += X[i][j];
        m /= n;
        for (int i = 0; i < n; ++i) X[i][j] -= m;
    }
    double my = 0;
    for (double v : y) my += v;
    my /= n;
    for (double& v : y) v -= my;

    Mat G(p, Vec(p, 0.0));                              // G = XᵀX
    Vec b(p, 0.0);                                      // b = Xᵀy
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < p; ++j) {
            b[j] += X[i][j] * y[i];
            for (int k = 0; k < p; ++k) G[j][k] += X[i][j] * X[i][k];
        }
    Vec e;
    Mat V;
    jacobi_eigen(G, e, V);                              // G = V diag(e) Vᵀ，e = d²（奇异值的平方）
    Vec z(p, 0.0);                                      // z = Vᵀ b
    for (int j = 0; j < p; ++j)
        for (int k = 0; k < p; ++k) z[j] += V[k][j] * b[k];

    auto ridge = [&](double lam) {                      // β_λ = V diag(1/(e+λ)) z
        Vec beta(p, 0.0);
        for (int j = 0; j < p; ++j)
            for (int k = 0; k < p; ++k) beta[j] += V[j][k] * z[k] / (e[k] + lam);
        return beta;
    };
    auto norm2 = [&](double lam) {                      // t(λ) = Σ z_k² / (e_k + λ)²
        double s = 0;
        for (int k = 0; k < p; ++k) s += z[k] * z[k] / ((e[k] + lam) * (e[k] + lam));
        return s;
    };
    const double tmax = norm2(0.0);                     // λ = 0 就是 OLS（这里假设 XᵀX 可逆）
    double emax = 0;
    for (double v : e) emax = std::max(emax, v);
    std::printf("t_max=%.6f\n", tmax);

    int k;
    std::cin >> k;
    for (int q = 0; q < k; ++q) {
        double frac;
        std::cin >> frac;
        const double t = frac * tmax;
        double lo = 1e-12, hi = 1.0;                    // 二分：t(λ) 严格递减
        while (norm2(hi) > t) hi *= 2;
        for (int it = 0; it < 200; ++it) {
            const double mid = std::sqrt(lo * hi);      // 在 log λ 上取中点
            (norm2(mid) > t ? lo : hi) = mid;
        }
        const double lam = std::sqrt(lo * hi);
        const Vec bp = ridge(lam);

        Vec bc(p, 0.0);                                 // 投影梯度下降：不用任何公式解约束形式
        const double step = 1.0 / (2 * emax);
        for (int it = 0; it < 20000; ++it) {
            Vec grad(p, 0.0);                           // ∇RSS = 2(Gβ − b)
            for (int j = 0; j < p; ++j) {
                for (int m = 0; m < p; ++m) grad[j] += 2 * G[j][m] * bc[m];
                grad[j] -= 2 * b[j];
            }
            double n2 = 0;
            for (int j = 0; j < p; ++j) { bc[j] -= step * grad[j]; n2 += bc[j] * bc[j]; }
            if (n2 > t) {                               // 出了球就缩回球面
                const double s = std::sqrt(t / n2);
                for (double& v : bc) v *= s;
            }
        }
        double diff = 0, num = 0, den = 0;              // KKT：Xᵀ(y − Xβ) = λβ → λ = βᵀ(b − Gβ)/‖β‖²
        for (int j = 0; j < p; ++j) {
            diff = std::max(diff, std::fabs(bp[j] - bc[j]));
            double gb = 0;
            for (int m = 0; m < p; ++m) gb += G[j][m] * bc[m];
            num += bc[j] * (b[j] - gb);
            den += bc[j] * bc[j];
        }
        std::printf("t=%.4f lambda=%.6f penalized=(", t, lam);
        for (int j = 0; j < p; ++j) std::printf("%s%.6f", j ? ", " : "", bp[j]);
        std::printf(") constrained=(");
        for (int j = 0; j < p; ++j) std::printf("%s%.6f", j ? ", " : "", bc[j]);
        std::printf(") max_diff=%.1e kkt_lambda=%.6f\n", diff, num / den);
    }
    return 0;
}
