// 第 100 题：前向选择（每一步挑和残差偏相关最大的特征，再把它的方向从所有候选和残差里正交掉）。C++17，只用标准库。
// 输入：n p k，然后 n 行，每行 p 个特征和 1 个 y。输出：依次选中的特征下标和当时的得分。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    size_t n, p, k;
    std::cin >> n >> p >> k;
    std::vector<std::vector<double>> R(p, std::vector<double>(n));   // 按列存：R[j] 是第 j 个候选
    std::vector<double> r(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < p; ++j) std::cin >> R[j][i];
        std::cin >> r[i];
    }
    auto center = [n](std::vector<double>& v, bool scale) {          // 去均值（特征再除以标准差）
        double m = 0, s = 0;
        for (double x : v) m += x;
        m /= n;
        for (double& x : v) { x -= m; s += x * x; }
        if (scale) { s = std::sqrt(s / n); for (double& x : v) x /= s; }
    };
    for (auto& c : R) center(c, true);
    center(r, false);
    std::vector<bool> used(p, false);
    for (size_t step = 0; step < k; ++step) {
        size_t best = p; double bs = -1;
        for (size_t j = 0; j < p; ++j) {
            if (used[j]) continue;
            double dot = 0, nn = 0;
            for (size_t i = 0; i < n; ++i) { dot += R[j][i] * r[i]; nn += R[j][i] * R[j][i]; }
            if (nn < 1e-16) continue;                                 // 已被前面的特征完全解释
            const double s = std::fabs(dot) / std::sqrt(nn);          // 和残差的偏相关（差一个常数）
            if (s > bs) { bs = s; best = j; }
        }
        if (best == p) break;
        used[best] = true;
        std::vector<double> q = R[best];
        double qn = 0;
        for (double x : q) qn += x * x;
        qn = std::sqrt(qn);
        for (double& x : q) x /= qn;                                  // 新方向，单位长度
        for (size_t j = 0; j < p; ++j) {                              // 所有候选去掉这个方向
            double d = 0;
            for (size_t i = 0; i < n; ++i) d += q[i] * R[j][i];
            for (size_t i = 0; i < n; ++i) R[j][i] -= d * q[i];
        }
        double d = 0;
        for (size_t i = 0; i < n; ++i) d += q[i] * r[i];
        for (size_t i = 0; i < n; ++i) r[i] -= d * q[i];              // 残差也去掉
        std::printf("step %zu feature %zu score %.6f\n", step + 1, best, bs);
    }
    return 0;
}
