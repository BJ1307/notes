// 第 71 题：LeetCode 198 打家劫舍 + 推广：带权区间调度（C++17）。
// 用法（stdin）：
//   rob n a1 .. an          输出最多能拿的钱和偷了哪几家（下标从 0 开始）
//   jobs m s1 e1 w1 ...     m 个机会 [s, e) 收益 w，输出互不重叠时的最大总收益和选中的下标
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

// f[i] = max(f[i−1], f[i−2] + a[i−1])：第 i 家偷还是不偷
std::pair<long long, std::vector<int>> rob(const std::vector<long long>& a) {
    const size_t n = a.size();
    std::vector<long long> f(n + 1, 0);
    for (size_t i = 1; i <= n; ++i) f[i] = std::max(f[i - 1], (i >= 2 ? f[i - 2] : 0) + a[i - 1]);
    std::vector<int> picked;
    for (size_t i = n; i >= 1;) {                    // 倒着找回选择
        if (f[i] == f[i - 1]) { --i; continue; }     // 没偷第 i 家
        picked.push_back(static_cast<int>(i - 1));
        if (i < 2) break;
        i -= 2;
    }
    std::reverse(picked.begin(), picked.end());
    return {f[n], picked};
}

struct Job { long long s, e, w; };

// 按结束时间排序；f[j] = max(f[j−1], w_j + f[p(j)])，p(j) = 结束时间 ≤ s_j 的机会个数（二分）
std::pair<long long, std::vector<int>> weighted(const std::vector<Job>& jobs) {
    const size_t m = jobs.size();
    std::vector<int> order(m);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int x, int y) { return jobs[x].e < jobs[y].e; });
    std::vector<long long> ends(m), f(m + 1, 0);
    for (size_t j = 0; j < m; ++j) ends[j] = jobs[order[j]].e;
    std::vector<size_t> prev(m + 1, 0);
    std::vector<char> take(m + 1, 0);
    for (size_t j = 1; j <= m; ++j) {
        const Job& jb = jobs[order[j - 1]];
        const size_t p = static_cast<size_t>(std::upper_bound(ends.begin(), ends.begin() + static_cast<long>(j - 1), jb.s) - ends.begin());
        prev[j] = p;
        if (jb.w + f[p] > f[j - 1]) { f[j] = jb.w + f[p]; take[j] = 1; }
        else f[j] = f[j - 1];
    }
    std::vector<int> chosen;
    for (size_t j = m; j > 0;) {
        if (take[j]) { chosen.push_back(order[j - 1]); j = prev[j]; }
        else --j;
    }
    std::sort(chosen.begin(), chosen.end());
    return {f[m], chosen};
}

void print(const char* name, const std::pair<long long, std::vector<int>>& r) {
    std::printf("%s %lld", name, r.first);
    for (int i : r.second) std::printf(" %d", i);
    std::printf("\n");
}

int main() {
    std::string mode;
    while (std::cin >> mode) {
        size_t n;
        std::cin >> n;
        if (mode == "rob") {
            std::vector<long long> a(n);
            for (auto& x : a) std::cin >> x;
            print("rob", rob(a));
        } else {
            std::vector<Job> jobs(n);
            for (auto& j : jobs) std::cin >> j.s >> j.e >> j.w;
            print("jobs", weighted(jobs));
        }
    }
    return 0;
}
