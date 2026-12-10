// 第 69 题：LeetCode 1381 带增量操作的栈，所有操作 O(1)（C++17）。
// 用法（stdin）：第一行 maxSize；之后每行 push x | pop | inc k val，每个 pop 输出一行结果。
// 或者：bench N K  比较懒标记和逐个加的用时（栈里 N 个元素，做 N 次 increment(K, 1)）
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

class CustomStack {
    size_t cap_;
    std::vector<long long> st_, inc_;   // inc_[i]：位置 0..i 都还要加的量，只记在 i 处
public:
    explicit CustomStack(size_t max_size) : cap_(max_size) { st_.reserve(max_size); inc_.reserve(max_size); }
    void push(long long x) {
        if (st_.size() < cap_) { st_.push_back(x); inc_.push_back(0); }
    }
    long long pop() {
        if (st_.empty()) return -1;
        const size_t i = st_.size() - 1;
        if (i > 0) inc_[i - 1] += inc_[i];   // 欠账往下传
        const long long v = st_[i] + inc_[i];
        st_.pop_back();
        inc_.pop_back();
        return v;
    }
    void increment(size_t k, long long val) {
        const size_t m = std::min(k, st_.size());
        if (m > 0) inc_[m - 1] += val;      // O(1)
    }
};

class NaiveStack {                          // 对照：increment 逐个加，O(k)
    size_t cap_;
    std::vector<long long> st_;
public:
    explicit NaiveStack(size_t c) : cap_(c) {}
    void push(long long x) { if (st_.size() < cap_) st_.push_back(x); }
    long long pop() { if (st_.empty()) return -1; long long v = st_.back(); st_.pop_back(); return v; }
    void increment(size_t k, long long val) { for (size_t i = 0; i < std::min(k, st_.size()); ++i) st_[i] += val; }
};

template <class S>
double bench_one(size_t n, size_t k, long long& check) {
    S s(n);
    for (size_t i = 0; i < n; ++i) s.push(static_cast<long long>(i));
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < n; ++r) s.increment(k, 1);
    check = 0;
    for (size_t i = 0; i < n; ++i) check += s.pop();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::string first;
    std::cin >> first;
    if (first == "bench") {
        size_t n, k;
        std::cin >> n >> k;
        long long c1 = 0, c2 = 0;
        const double t1 = bench_one<CustomStack>(n, k, c1), t2 = bench_one<NaiveStack>(n, k, c2);
        std::printf("bench n %zu k %zu lazy_ms %.2f naive_ms %.2f same %s\n", n, k, t1, t2, c1 == c2 ? "yes" : "no");
        return 0;
    }
    CustomStack s(std::stoul(first));
    std::string op;
    while (std::cin >> op) {
        if (op == "push") { long long x; std::cin >> x; s.push(x); }
        else if (op == "pop") std::printf("%lld\n", s.pop());
        else { size_t k; long long v; std::cin >> k >> v; s.increment(k, v); }
    }
    return 0;
}
