#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

// 在线"留或丢"，让留下的样本 ~ Uniform[lo, hi]。
// x 落在第 j 格时，以 p_j = n_min / n_j 的概率留下。内存 O(k)，每个样本平均 O(1)。
class UniformResampler {
public:
    UniformResampler(double lo, double hi, std::size_t k, std::uint64_t seed = 42)
        : lo_(lo), k_(k), counts_(k, 0), n_at_min_(k), rng_(seed) {
        if (!(hi > lo) || k == 0) throw std::invalid_argument("need hi > lo and k >= 1");
        inv_width_ = static_cast<double>(k) / (hi - lo);   // 先检查再除，乘法比除法快
    }

    // 喂一个样本：true = 留下，false = 丢掉
    bool offer(double x) {
        const std::size_t j = bin(x);
        increment(j);                                       // 先学习，再决定
        // u < n_min / n_j  等价于  u * n_j < n_min，省掉一次除法
        return uniform01() * static_cast<double>(counts_[j]) < static_cast<double>(min_count_);
    }

    std::uint64_t min_count() const { return min_count_; }
    const std::vector<std::uint64_t>& counts() const { return counts_; }

private:
    std::size_t bin(double x) const {
        const double t = (x - lo_) * inv_width_;
        if (!(t >= 0.0)) return 0;                          // 负数或 NaN
        if (t >= static_cast<double>(k_)) return k_ - 1;    // x >= hi；也避免了越界转换的未定义行为
        return static_cast<std::size_t>(t);
    }

    void increment(std::size_t j) {
        const std::uint64_t c = counts_[j]++;
        if (c == min_count_ && --n_at_min_ == 0) {          // 最后一个停在最小值上的格子也被加了 1
            ++min_count_;
            n_at_min_ = static_cast<std::size_t>(
                std::count(counts_.begin(), counts_.end(), min_count_));   // 总共只扫 n_min 次
        }
    }

    double uniform01() { return static_cast<double>(rng_() >> 11) * 0x1.0p-53; }  // 53 位随机数 -> [0, 1)

    double lo_;
    std::size_t k_;
    double inv_width_ = 0.0;
    std::vector<std::uint64_t> counts_;   // n_j；uint64 不会溢出
    std::uint64_t min_count_ = 0;         // n_min
    std::size_t n_at_min_;                // 有几个格子的计数正好等于 n_min
    std::mt19937_64 rng_;
};
