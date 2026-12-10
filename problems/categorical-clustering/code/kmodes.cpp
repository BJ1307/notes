// 第 79 题：k-modes 聚类（C++17，只用标准库），和 Python 的 kmodes 逐步相同。
// 用法（stdin）：N M C K N_INIT SEED，然后 N 行、每行 M 个 0..C−1 的整数
// 输出：最好的那次的总距离、迭代次数、每类的人数，以及每类的中心（每道题的众数）
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

using Matrix = std::vector<std::vector<int>>;

std::vector<double> uniforms01(uint64_t seed, size_t n) {
    std::vector<double> u(n);
    uint64_t s = seed;
    for (auto& v : u) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        v = static_cast<double>(z >> 11) * std::ldexp(1.0, -53);
    }
    return u;
}

int hamming(const std::vector<int>& a, const std::vector<int>& b) {     // 不相同的题数
    int d = 0;
    for (size_t j = 0; j < a.size(); ++j) d += (a[j] != b[j]);
    return d;
}

struct Result {
    std::vector<int> labels;
    Matrix centers;
    long cost;
    int iters;
};

Result kmodes_once(const Matrix& X, int K, int C, uint64_t seed, int max_iter = 100) {
    const size_t N = X.size(), M = X[0].size();
    // 初始中心：随机挑 K 个不同的行（下标不同、内容也不同）
    const auto u = uniforms01(seed, static_cast<size_t>(10 * K + 100));
    std::vector<size_t> chosen;
    size_t t = 0;
    while (static_cast<int>(chosen.size()) < K) {
        const size_t i = static_cast<size_t>(u[t++] * static_cast<double>(N));
        bool dup = false;
        for (size_t c : chosen) dup = dup || c == i || X[c] == X[i];
        if (!dup) chosen.push_back(i);
    }
    Matrix centers;
    for (size_t c : chosen) centers.push_back(X[c]);
    std::vector<int> labels(N, -1);
    int it = 0;
    for (; it < max_iter; ++it) {
        bool changed = false;
        for (size_t i = 0; i < N; ++i) {                 // 分配：最近的中心，平局取编号小的
            int best = 0, bd = hamming(X[i], centers[0]);
            for (int k = 1; k < K; ++k) {
                const int d = hamming(X[i], centers[static_cast<size_t>(k)]);
                if (d < bd) { bd = d; best = k; }
            }
            if (labels[i] != best) { labels[i] = best; changed = true; }
        }
        if (!changed) break;
        for (int k = 0; k < K; ++k) {                    // 更新：每类每题取众数，平局取编号小的选项
            std::vector<std::vector<int>> cnt(M, std::vector<int>(static_cast<size_t>(C), 0));
            int members = 0;
            for (size_t i = 0; i < N; ++i)
                if (labels[i] == k) {
                    ++members;
                    for (size_t j = 0; j < M; ++j) ++cnt[j][static_cast<size_t>(X[i][j])];
                }
            if (members == 0) continue;                  // 空类保留原来的中心
            for (size_t j = 0; j < M; ++j) {
                int arg = 0;
                for (int c = 1; c < C; ++c)
                    if (cnt[j][static_cast<size_t>(c)] > cnt[j][static_cast<size_t>(arg)]) arg = c;
                centers[static_cast<size_t>(k)][j] = arg;
            }
        }
    }
    long cost = 0;
    for (size_t i = 0; i < N; ++i) cost += hamming(X[i], centers[static_cast<size_t>(labels[i])]);
    return {labels, centers, cost, it + 1};
}

int main() {
    size_t N, M;
    int C, K, n_init;
    uint64_t seed;
    std::cin >> N >> M >> C >> K >> n_init >> seed;
    Matrix X(N, std::vector<int>(M));
    for (auto& row : X)
        for (int& v : row) std::cin >> v;
    Result best;
    bool have = false;
    for (int r = 0; r < n_init; ++r) {                   // 多次初始化，留总距离最小的
        Result res = kmodes_once(X, K, C, seed + static_cast<uint64_t>(r));
        if (!have || res.cost < best.cost) { best = res; have = true; }
    }
    std::printf("cost %ld iters %d sizes", best.cost, best.iters);
    std::vector<int> sizes(static_cast<size_t>(K), 0);
    for (int l : best.labels) ++sizes[static_cast<size_t>(l)];
    for (int s : sizes) std::printf(" %d", s);
    std::printf("\n");
    for (const auto& c : best.centers) {
        std::printf("center");
        for (int v : c) std::printf(" %d", v);
        std::printf("\n");
    }
    return 0;
}
