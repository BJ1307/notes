// 第 69 题：测速。栈里 n 个元素，做 n 次 increment(k, 1)，再全部弹出；比较便利贴和逐个加。C++17
// 用法（stdin 一行）：n k
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <vector>

class LazyStack {                                // 和考场版一样的便利贴做法
    std::size_t cap_;
    std::vector<long long> st_, inc_;
public:
    explicit LazyStack(std::size_t c) : cap_(c) { st_.reserve(c); inc_.reserve(c); }
    void push(long long x) { if (st_.size() < cap_) { st_.push_back(x); inc_.push_back(0); } }
    long long pop() {
        if (st_.empty()) return -1;
        const std::size_t i = st_.size() - 1;
        if (i > 0) inc_[i - 1] += inc_[i];
        const long long v = st_[i] + inc_[i];
        st_.pop_back();
        inc_.pop_back();
        return v;
    }
    void increment(std::size_t k, long long val) {
        const std::size_t m = std::min(k, st_.size());
        if (m > 0) inc_[m - 1] += val;
    }
};

class NaiveStack {                               // 对照：increment 逐个加，O(k)
    std::size_t cap_;
    std::vector<long long> st_;
public:
    explicit NaiveStack(std::size_t c) : cap_(c) { st_.reserve(c); }
    void push(long long x) { if (st_.size() < cap_) st_.push_back(x); }
    long long pop() {
        if (st_.empty()) return -1;
        const long long v = st_.back();
        st_.pop_back();
        return v;
    }
    void increment(std::size_t k, long long val) {
        const std::size_t m = std::min(k, st_.size());
        for (std::size_t i = 0; i < m; ++i) st_[i] += val;
    }
};

template <class S>
double bench_one(std::size_t n, std::size_t k, long long& check) {   // 返回毫秒；check 是所有弹出值之和
    S s(n);
    for (std::size_t i = 0; i < n; ++i) s.push(static_cast<long long>(i));
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t r = 0; r < n; ++r) s.increment(k, 1);
    check = 0;
    for (std::size_t i = 0; i < n; ++i) check += s.pop();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::size_t n = 0, k = 0;
    std::cin >> n >> k;
    long long c1 = 0, c2 = 0;
    const double t1 = bench_one<LazyStack>(n, k, c1);
    const double t2 = bench_one<NaiveStack>(n, k, c2);
    std::printf("n %zu k %zu lazy_ms %.3f naive_ms %.3f same %s\n", n, k, t1, t2, c1 == c2 ? "yes" : "no");
    return 0;
}
