// 第 95 题：两个模型在同一批验证样本上的逐样本平方误差 → 配对比较（C++17，只用标准库）。
// 输入（stdin）：n lag，然后 n 个 e_A²，然后 n 个 e_B²。
// 输出：两个 MSE、“比较两个数”的标准误、配对差的均值 / 标准差 / 标准误 / t、Newey–West 标准误 / t。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    size_t n, lag;
    std::cin >> n >> lag;
    std::vector<double> a(n), b(n), d(n);
    for (auto& v : a) std::cin >> v;
    for (auto& v : b) std::cin >> v;
    double ma = 0, mb = 0, md = 0;
    for (size_t i = 0; i < n; ++i) {
        d[i] = b[i] - a[i];                         // 每个样本上 B 比 A 多出来的平方误差
        ma += a[i]; mb += b[i]; md += d[i];
    }
    ma /= n; mb /= n; md /= n;
    double va = 0, vb = 0, vd = 0;
    for (size_t i = 0; i < n; ++i) {
        va += (a[i] - ma) * (a[i] - ma);
        vb += (b[i] - mb) * (b[i] - mb);
        vd += (d[i] - md) * (d[i] - md);
    }
    const double sd_d = std::sqrt(vd / (n - 1));
    const double se_naive = std::sqrt(va / (n - 1) / n + vb / (n - 1) / n);   // 当成两个独立的数
    const double se_pair = sd_d / std::sqrt(static_cast<double>(n));           // 配对：只看差
    // Newey–West：γ0 + 2Σ(1 − k/(L+1))γk，γk 是 d 的 k 阶自协方差（除以 n）
    double s = vd / n;
    for (size_t k = 1; k <= lag; ++k) {
        double g = 0;
        for (size_t i = k; i < n; ++i) g += (d[i] - md) * (d[i - k] - md);
        s += 2.0 * (1.0 - static_cast<double>(k) / (lag + 1)) * g / n;
    }
    const double se_nw = std::sqrt(s / n);
    std::printf("mseA %.10f mseB %.10f diff %.10f se_naive %.10f\n", ma, mb, md, se_naive);
    std::printf("sd_d %.10f se_pair %.10f t_pair %.6f se_nw %.10f t_nw %.6f\n", sd_d, se_pair, md / se_pair, se_nw,
                md / se_nw);
    return 0;
}
