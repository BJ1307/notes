// 第 72 题：LeetCode 56 合并区间 + 扫描线求最多重叠数（C++17）。
// 用法（stdin）：每组一行 "n s1 e1 s2 e2 ..."，输出合并后的区间和最多重叠数。
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <utility>
#include <vector>

using Interval = std::pair<long long, long long>;   // 闭区间 [first, second]

std::vector<Interval> merge(std::vector<Interval> iv) {
    std::sort(iv.begin(), iv.end());                 // 按开始排序，开始相同按结束
    std::vector<Interval> out;
    for (const auto& [s, e] : iv) {
        if (!out.empty() && s <= out.back().second)  // 重叠或相接：延长最后一段
            out.back().second = std::max(out.back().second, e);
        else
            out.push_back({s, e});                   // 否则开一段新的
    }
    return out;
}

int max_overlap(const std::vector<Interval>& iv) {
    std::vector<std::pair<long long, int>> ev;       // (时刻, −1 = 开始 / +1 = 结束)
    for (const auto& [s, e] : iv) { ev.push_back({s, -1}); ev.push_back({e, 1}); }
    std::sort(ev.begin(), ev.end());                 // 同一时刻 −1 在前：先开始后结束
    int cur = 0, best = 0;
    for (const auto& [t, k] : ev) {
        cur += (k == -1) ? 1 : -1;
        best = std::max(best, cur);
    }
    return best;
}

int main() {
    size_t n;
    while (std::cin >> n) {
        std::vector<Interval> iv(n);
        for (auto& [s, e] : iv) std::cin >> s >> e;
        const auto m = merge(iv);
        std::printf("merged");
        for (const auto& [s, e] : m) std::printf(" [%lld,%lld]", s, e);
        std::printf(" overlap %d\n", max_overlap(iv));
    }
    return 0;
}
