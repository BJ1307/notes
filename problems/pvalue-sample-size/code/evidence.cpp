// 第 26 题：同样的 p 值、不同的样本量，证据有多强（C++ 版，和 evidence.py 一致）。
// 每行输入两种格式之一：
//   p n delta tau prior_null      → 输出 z、效应估计、95% 区间、最大似然比、对 δ 的似然比、贝叶斯因子 BF10、P(H0|数据)、Sellke 上界、检验力
//   sim n studies tau seed        → 模拟很多研究，输出 p 在 [0.02, 0.04] 里时 H0 为真的比例，以及 p < 0.05 时 H0 为真的比例
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
using namespace std;

double Phi_sf(double x) { return 0.5 * erfc(x / sqrt(2.0)); }     // 标准正态的右尾概率 1 − Φ(x)

// 双侧 p 值 → |z|：解 2·(1 − Φ(z)) = p。右尾概率随 z 单调下降，用二分法即可（精度 1e-15 级别）
double z_from_p(double p) {
    double lo = 0.0, hi = 40.0;
    for (int it = 0; it < 200; ++it) {
        double mid = 0.5 * (lo + hi);
        if (2 * Phi_sf(mid) > p) lo = mid; else hi = mid;           // 尾部概率还太大，说明 z 还不够大
    }
    return 0.5 * (lo + hi);
}

int main() {
    char head[32];
    while (scanf("%31s", head) == 1) {
        if (strcmp(head, "sim") == 0) {
            int n, studies; double tau; unsigned seed;
            if (scanf("%d %d %lf %u", &n, &studies, &tau, &seed) != 4) return 1;
            mt19937_64 rng(seed);
            normal_distribution<double> g(0.0, 1.0);
            uniform_real_distribution<double> u(0.0, 1.0);
            long bin = 0, bin_null = 0, sig = 0, sig_null = 0;
            for (int k = 0; k < studies; ++k) {
                bool null = u(rng) < 0.5;                          // 一半的研究效应真是 0
                double delta = null ? 0.0 : tau * g(rng);          // 其余的效应 δ ~ N(0, τ²)
                double z = delta * sqrt((double)n) + g(rng);       // z = d̂·√n/σ，σ = 1
                double p = 2 * Phi_sf(fabs(z));
                if (p > 0.02 && p < 0.04) { ++bin; bin_null += null; }
                if (p < 0.05) { ++sig; sig_null += null; }
            }
            printf("%.6f %.6f\n", (double)bin_null / bin, (double)sig_null / sig);
            continue;
        }
        double p = atof(head), n, delta, tau, prior_null;
        if (scanf("%lf %lf %lf %lf", &n, &delta, &tau, &prior_null) != 4) return 1;
        double z = z_from_p(p);
        double se = 1.0 / sqrt(n);                                 // σ = 1 时样本均值的标准误
        double d = z * se, q = z_from_p(0.05);                     // 效应估计；q = 1.96
        double max_lr = exp(z * z / 2);                            // 备择放在 δ = d̂ 时的似然比，和 n 无关
        double k = delta * sqrt(n);                                // 备择 δ 有几个标准误那么大
        double lr = exp(z * k - k * k / 2);                        // L(δ)/L(0)
        double r = n * tau * tau;
        double bf10 = exp(z * z / 2 * r / (1 + r)) / sqrt(1 + r);  // δ ~ N(0, τ²) 时的贝叶斯因子
        double odds = (1 - prior_null) / prior_null * bf10;        // 后验几率 = 先验几率 × 贝叶斯因子
        double post_null = 1 / (1 + odds);
        double sellke = 1 / (-exp(1.0) * p * log(p));              // BF10 的上界
        double pw = Phi_sf(q - k) + (1 - Phi_sf(-q - k));          // 检验力：Φ(k − q) + Φ(−q − k)
        printf("%.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g\n", z, d, d - q * se, d + q * se, max_lr, lr, bf10, post_null, sellke, pw);
    }
    return 0;
}
