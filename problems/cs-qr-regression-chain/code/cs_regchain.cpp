// 第 338 题：(1) 循环坐标下降解 Lasso，并核对最优性条件（KKT）；(2) 模拟样本方差除以 n 和 n − 1 的偏差。
// 用法：cs_regchain λ
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

double soft(double z, double t) { return z > t ? z - t : (z < -t ? z + t : 0.0); }   // 软阈值

int main(int argc, char** argv) {
    double lam = argc > 1 ? std::atof(argv[1]) : 0.1;
    const int n = 200, p = 6;
    std::mt19937_64 rng(1);
    std::normal_distribution<double> N01(0, 1);
    std::vector<double> X(n * p), y(n);
    const double beta_true[p] = {1, 0, 0.5, 0, -0.8, 0};
    for (int i = 0; i < n; ++i) {
        double z1 = N01(rng), z3 = N01(rng);
        double row[p] = {z1, 0.95 * z1 + std::sqrt(1 - 0.9025) * N01(rng), z3, 0.9 * z3 + std::sqrt(0.19) * N01(rng), N01(rng), N01(rng)};
        double s = 0;
        for (int j = 0; j < p; ++j) { X[i * p + j] = row[j]; s += row[j] * beta_true[j]; }
        y[i] = s + N01(rng);
    }
    std::vector<double> beta(p, 0.0), r = y, col(p, 0.0);
    for (int j = 0; j < p; ++j) for (int i = 0; i < n; ++i) col[j] += X[i * p + j] * X[i * p + j] / n;
    int it = 0;
    for (; it < 10000; ++it) {                                 // 循环坐标下降
        double delta = 0;
        for (int j = 0; j < p; ++j) {
            double z = 0;
            for (int i = 0; i < n; ++i) z += X[i * p + j] * r[i];
            z = z / n + col[j] * beta[j];                          // 去掉 β_j 自己之后的内积
            double nb = soft(z, lam) / col[j];
            for (int i = 0; i < n; ++i) r[i] -= X[i * p + j] * (nb - beta[j]);
            delta = std::max(delta, std::fabs(nb - beta[j]));
            beta[j] = nb;
        }
        if (delta < 1e-13) break;
    }
    double kkt = 0;                                            // 最优性条件的最大违反量
    for (int j = 0; j < p; ++j) {
        double g = 0;
        for (int i = 0; i < n; ++i) g += X[i * p + j] * r[i];
        g /= n;
        double v = beta[j] != 0 ? std::fabs(g - lam * (beta[j] > 0 ? 1 : -1)) : std::max(0.0, std::fabs(g) - lam);
        kkt = std::max(kkt, v);
    }
    std::printf("λ = %.2f：%d 轮收敛，β =", lam, it + 1);
    for (double b : beta) std::printf(" %.4f", b);
    std::printf("，KKT 违反量 %.1e\n", kkt);

    for (int m : {2, 3, 5, 10}) {                              // 样本方差的偏差
        double sn = 0, sn1 = 0; const int T = 400000;
        for (int t = 0; t < T; ++t) {
            double v[10], mean = 0, ss = 0;
            for (int k = 0; k < m; ++k) { v[k] = N01(rng); mean += v[k]; }
            mean /= m;
            for (int k = 0; k < m; ++k) ss += (v[k] - mean) * (v[k] - mean);
            sn += ss / m; sn1 += ss / (m - 1);
        }
        std::printf("n = %2d：除以 n 的平均 %.4f（理论 %.4f），除以 n − 1 的平均 %.4f（理论 1）\n", m, sn / T, (m - 1.0) / m, sn1 / T);
    }
}
