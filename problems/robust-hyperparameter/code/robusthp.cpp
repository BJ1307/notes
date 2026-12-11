// 第 94 题：在格点上的验证分数里选稳健的超参数（C++17，只用标准库）。
// 输入（stdin）：
//   G tau K h_1 … h_K
//   f1[0] … f1[G−1]          第一折的分数
//   f2[0] … f2[G−1]          第二折的分数
// 输出：直接取最大的下标；每个 h 平滑后取最大的下标；嵌套验证选出的 h 和最终下标。
// 格点是 [0, 1] 上等距的 G 个点，和 Python 的 THETA 一致。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

// 行归一化的高斯核：K[i][j] ∝ exp(−(θi − θj)² / (2h²))，每一行加起来是 1
Mat kernel(size_t G, double h) {
    Mat K(G, Vec(G));
    for (size_t i = 0; i < G; ++i) {
        double s = 0;
        for (size_t j = 0; j < G; ++j) {
            const double d = (static_cast<double>(i) - static_cast<double>(j)) / (G - 1) / h;
            K[i][j] = std::exp(-0.5 * d * d);
            s += K[i][j];
        }
        for (double& v : K[i]) v /= s;
    }
    return K;
}

size_t argmax(const Vec& v) {
    size_t best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = i;          // 严格大于：平局取下标小的，和 numpy 的 argmax 一致
    return best;
}

Vec smooth_vec(const Mat& K, const Vec& f) {
    Vec out(f.size(), 0.0);
    for (size_t i = 0; i < f.size(); ++i)
        for (size_t j = 0; j < f.size(); ++j) out[i] += K[i][j] * f[j];
    return out;
}

int main() {
    size_t G, K;
    double tau;
    std::cin >> G >> tau >> K;
    Vec hs(K);
    for (auto& h : hs) std::cin >> h;
    Vec f1(G), f2(G), f(G);
    for (auto& v : f1) std::cin >> v;
    for (auto& v : f2) std::cin >> v;
    for (size_t i = 0; i < G; ++i) f[i] = (f1[i] + f2[i]) / 2;      // 两折平均

    std::printf("raw %zu\n", argmax(f));
    const Mat W = kernel(G, tau);                                     // 按漂移分布给邻域打分用
    double best_score = -1e300, best_h = hs[0];
    for (double h : hs) {
        const Mat Kh = kernel(G, h);
        std::printf("smooth h %g -> %zu\n", h, argmax(smooth_vec(Kh, f)));
        // 嵌套验证：用一折选，用另一折在选中点附近按 τ 加权打分，两个方向取平均
        const size_t i1 = argmax(smooth_vec(Kh, f1)), i2 = argmax(smooth_vec(Kh, f2));
        double s1 = 0, s2 = 0;
        for (size_t j = 0; j < G; ++j) { s1 += W[i1][j] * f2[j]; s2 += W[i2][j] * f1[j]; }
        const double score = (s1 + s2) / 2;
        if (score > best_score) { best_score = score; best_h = h; }   // 严格大于：平局取先出现的 h
    }
    std::printf("nested h %g -> %zu\n", best_h, argmax(smooth_vec(kernel(G, best_h), f)));
    return 0;
}
