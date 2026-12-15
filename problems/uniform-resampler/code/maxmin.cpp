// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra -o maxmin maxmin.cpp && ./maxmin
#include <algorithm>
#include <cstdio>
#include <deque>
#include <random>
#include <unordered_map>
#include <vector>

// 加 1、减 1 都有时维护最大值和最小值：level_[h] 是停在高度 h 的格子数
class LevelTracker {
public:
    explicit LevelTracker(const std::vector<long long>& counts) : counts_(counts) {
        for (long long c : counts_) ++level_[c];
        mx_ = *std::max_element(counts_.begin(), counts_.end());
        mn_ = *std::min_element(counts_.begin(), counts_.end());
    }

    void move(std::size_t j, int d) {                   // d 是 +1 或 -1
        const long long old = counts_[j], now = old + d;
        counts_[j] = now;
        if (--level_[old] == 0) level_.erase(old);        // 这一层空了就删掉
        ++level_[now];                                    // 不存在的键会先建成 0
        const bool old_gone = level_.count(old) == 0;
        if (now > mx_) mx_ = now;                         // 冲破天花板
        else if (old == mx_ && old_gone) mx_ = now;       // 从天花板离开，且那层空了
        if (now < mn_) mn_ = now;
        else if (old == mn_ && old_gone) mn_ = now;
    }

    long long max() const { return mx_; }
    long long min() const { return mn_; }

private:
    std::vector<long long> counts_;
    std::unordered_map<long long, long long> level_;
    long long mx_ = 0, mn_ = 0;
};

// 长度为 W 的滑动窗口最大值：单调递减队列
std::vector<int> window_max(const std::vector<int>& xs, std::size_t W) {
    std::deque<std::size_t> dq;                           // 存下标，对应的值从队头到队尾递减
    std::vector<int> out;
    for (std::size_t i = 0; i < xs.size(); ++i) {
        while (!dq.empty() && xs[dq.back()] <= xs[i]) dq.pop_back();
        dq.push_back(i);
        if (dq.front() + W <= i) dq.pop_front();          // 队头滑出窗口；写成加法，无符号数不会减成负数
        if (i + 1 >= W) out.push_back(xs[dq.front()]);
    }
    return out;
}

int main() {
    std::mt19937_64 rng(7);

    std::vector<long long> c(50, 100);                    // 1. 随机加减 1，和每次扫一遍对比
    LevelTracker t(c);
    int bad = 0;
    for (int step = 0; step < 200000; ++step) {
        const std::size_t j = rng() % c.size();
        const int d = (rng() & 1) ? 1 : -1;
        c[j] += d;
        t.move(j, d);
        bad += t.max() != *std::max_element(c.begin(), c.end());
        bad += t.min() != *std::min_element(c.begin(), c.end());
    }
    std::printf("level tracker: 200000 moves, mismatches %d\n", bad);

    for (int v : window_max({3, 1, 4, 1, 5, 9, 2, 6}, 3)) std::printf("%d ", v);   // 2. 小例子
    std::printf("\n");

    int bad2 = 0;                                         // 3. 随机数组，和暴力对比
    for (int rep = 0; rep < 2000; ++rep) {
        std::vector<int> xs(1 + rng() % 40);
        for (auto& x : xs) x = static_cast<int>(rng() % 10);
        const std::size_t W = 1 + rng() % xs.size();
        const auto got = window_max(xs, W);
        for (std::size_t i = 0; i + W <= xs.size(); ++i)
            bad2 += got[i] != *std::max_element(xs.begin() + i, xs.begin() + i + W);
    }
    std::printf("window max: 2000 random arrays, mismatches %d\n", bad2);
}
