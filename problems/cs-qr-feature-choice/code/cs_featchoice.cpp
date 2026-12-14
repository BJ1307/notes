// 第 339 题：特征很多（d ≫ n）时不形成 XᵀX，用共轭梯度解岭回归 (XᵀX + λI)β = Xᵀy。
// 每一步只做 X·p 和 Xᵀ·(X·p) 两次矩阵乘向量，代价 O(nd)；内存只需要 X 本身。
// 用法：cs_featchoice 行数 特征数 λ
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 2000;
    int d = argc > 2 ? std::atoi(argv[2]) : 20000;
    double lam = argc > 3 ? std::atof(argv[3]) : 0.1;
    std::mt19937_64 rng(4);
    std::normal_distribution<double> N01(0, 1);
    std::vector<double> X((size_t)n * d), y(n);                   // X 按行存
    for (auto& v : X) v = N01(rng) / std::sqrt(double(d));
    for (int i = 0; i < n; ++i) {                                 // y = 前 20 个特征之和 + 噪声
        double s = 0;
        for (int j = 0; j < 20; ++j) s += X[(size_t)i * d + j];
        y[i] = s + 0.5 * N01(rng);
    }
    auto Xv = [&](const std::vector<double>& v, std::vector<double>& out) {        // out = X v
        for (int i = 0; i < n; ++i) { double s = 0; for (int j = 0; j < d; ++j) s += X[(size_t)i * d + j] * v[j]; out[i] = s; }
    };
    auto Xtv = [&](const std::vector<double>& u, std::vector<double>& out) {       // out = Xᵀ u
        std::fill(out.begin(), out.end(), 0.0);
        for (int i = 0; i < n; ++i) for (int j = 0; j < d; ++j) out[j] += X[(size_t)i * d + j] * u[i];
    };
    std::vector<double> b(d), beta(d, 0.0), r(d), p(d), Ap(d), tmp(n);
    Xtv(y, b);
    r = b; p = r;
    double rs = 0, bb = 0;
    for (int j = 0; j < d; ++j) { rs += r[j] * r[j]; bb += b[j] * b[j]; }
    int it = 0;
    for (; it < 500 && std::sqrt(rs) > 1e-10 * std::sqrt(bb); ++it) {
        Xv(p, tmp); Xtv(tmp, Ap);                                    // Ap = Xᵀ X p + λ p
        double pAp = 0;
        for (int j = 0; j < d; ++j) { Ap[j] += lam * p[j]; pAp += p[j] * Ap[j]; }
        double a = rs / pAp, rs2 = 0;
        for (int j = 0; j < d; ++j) { beta[j] += a * p[j]; r[j] -= a * Ap[j]; rs2 += r[j] * r[j]; }
        for (int j = 0; j < d; ++j) p[j] = r[j] + rs2 / rs * p[j];
        rs = rs2;
    }
    // 核对：梯度 Xᵀ(y − Xβ) − λβ 应该是 0
    Xv(beta, tmp);
    for (int i = 0; i < n; ++i) tmp[i] = y[i] - tmp[i];
    Xtv(tmp, Ap);
    double g = 0;
    for (int j = 0; j < d; ++j) { double v = Ap[j] - lam * beta[j]; g += v * v; }
    std::printf("n = %d，d = %d：共轭梯度 %d 步收敛，梯度范数 / ‖Xᵀy‖ = %.2e，从没形成 %d × %d 的 XᵀX\n", n, d, it, std::sqrt(g / bb), d, d);
}
