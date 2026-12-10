// 第 75 题：按一组数的分布生成随机值（C++17，只用标准库）。和 Python 版用同样的随机数，抽到的样本逐个相同。
// 用法（stdin）：
//   alias K w1..wK M SEED     别名法：按权重抽 M 次，输出每个类别出现的次数
//   interp N x1..xN M SEED    排序后线性插值的逆分布函数抽样，输出前 5 个样本和 M 个样本的均值
//   boot N x1..xN M SEED      有放回地抽，输出前 5 个样本
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

std::vector<double> uniforms01(uint64_t seed, size_t n) {    // [0, 1) 的均匀数，取 53 位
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

// Vose 别名法：prob[i] 是格子 i 留给自己的比例，alias[i] 是剩下部分属于谁
void alias_build(const std::vector<double>& w, std::vector<double>& prob, std::vector<size_t>& alias) {
    const size_t n = w.size();
    double total = 0;
    for (double v : w) total += v;
    std::vector<double> scaled(n);
    for (size_t i = 0; i < n; ++i) scaled[i] = w[i] / total * static_cast<double>(n);
    prob.assign(n, 0.0);
    alias.assign(n, 0);
    std::vector<size_t> small, large;
    for (size_t i = 0; i < n; ++i) (scaled[i] < 1.0 ? small : large).push_back(i);
    while (!small.empty() && !large.empty()) {
        const size_t s = small.back(); small.pop_back();
        const size_t l = large.back(); large.pop_back();
        prob[s] = scaled[s];
        alias[s] = l;                                        // 矮柱 s 用高柱 l 补满
        scaled[l] -= 1.0 - scaled[s];
        (scaled[l] < 1.0 ? small : large).push_back(l);
    }
    for (size_t i : large) prob[i] = 1.0;
    for (size_t i : small) prob[i] = 1.0;
}

int main() {
    std::string mode;
    size_t n, m;
    uint64_t seed;
    std::cin >> mode >> n;
    std::vector<double> x(n);
    for (double& v : x) std::cin >> v;
    std::cin >> m >> seed;
    if (mode == "alias") {
        std::vector<double> prob;
        std::vector<size_t> alias;
        alias_build(x, prob, alias);
        const auto u = uniforms01(seed, 2 * m);
        std::vector<long> count(n, 0);
        for (size_t k = 0; k < m; ++k) {
            const size_t i = static_cast<size_t>(std::floor(u[2 * k] * static_cast<double>(n)));   // 均匀挑一个格子
            ++count[u[2 * k + 1] < prob[i] ? i : alias[i]];                                        // 再扔一次硬币
        }
        std::printf("alias");
        for (long c : count) std::printf(" %ld", c);
        std::printf("\n");
    } else if (mode == "interp") {
        std::sort(x.begin(), x.end());
        const auto u = uniforms01(seed, m);
        double mean = 0;
        std::printf("interp");
        for (size_t k = 0; k < m; ++k) {
            const double pos = u[k] * static_cast<double>(n - 1);
            const size_t i = static_cast<size_t>(std::floor(pos));
            const double v = x[i] + (pos - static_cast<double>(i)) * (x[i + 1] - x[i]);   // 相邻两个数之间线性插值
            if (k < 5) std::printf(" %.10f", v);
            mean += v;
        }
        std::printf(" mean %.10f\n", mean / static_cast<double>(m));
    } else if (mode == "boot") {
        const auto u = uniforms01(seed, m);
        std::printf("boot");
        for (size_t k = 0; k < std::min<size_t>(m, 5); ++k) std::printf(" %.10f", x[static_cast<size_t>(std::floor(u[k] * static_cast<double>(n)))]);
        std::printf("\n");
    }
    return 0;
}
