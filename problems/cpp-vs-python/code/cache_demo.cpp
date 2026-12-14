// 第 63 题拓展：同样 n 个数求和，连续数组、按打乱的指针跳转（像 Python 的 list）、链表，各要多久
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <list>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

template <class F>
double best_ms(F f, int repeat = 5) {
    double best = 1e30;
    for (int r = 0; r < repeat; ++r) {
        const auto t0 = Clock::now();
        f();
        best = std::min(best, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    return best;
}

int main() {
    const std::size_t n = 4'000'000;
    std::vector<double> vec(n);
    std::iota(vec.begin(), vec.end(), 0.0);                      // 0, 1, 2, ...

    std::vector<std::unique_ptr<double>> boxes(n);                // 每个数单独 new 一个，像 Python 的 float 对象
    for (std::size_t i = 0; i < n; ++i) boxes[i] = std::make_unique<double>(vec[i]);
    std::vector<double*> ptrs(n);
    for (std::size_t i = 0; i < n; ++i) ptrs[i] = boxes[i].get();
    std::mt19937_64 rng(63);
    std::shuffle(ptrs.begin(), ptrs.end(), rng);                 // 打乱指针的顺序：遍历时在内存里到处跳

    std::list<double> lst(vec.begin(), vec.end());                // 链表：每个节点单独分配，靠指针串起来

    double s1 = 0, s2 = 0, s3 = 0;
    const double t1 = best_ms([&] { s1 = 0; for (double v : vec) s1 += v; });
    const double t2 = best_ms([&] { s2 = 0; for (const double* p : ptrs) s2 += *p; });
    const double t3 = best_ms([&] { s3 = 0; for (double v : lst) s3 += v; });
    std::printf("contiguous %.3f ms sum %.0f\n", t1, s1);
    std::printf("shuffled_pointers %.3f ms sum %.0f\n", t2, s2);
    std::printf("linked_list %.3f ms sum %.0f\n", t3, s3);
    return 0;
}
