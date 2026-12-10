// 第 63 题：和 bench.py 同样的几个测量，用 C++17 写（只用标准库）。
// 用法（stdin 一行）：
//   sum N               0 + 1 + … + (N−1)，以及用时
//   path N SEED         依赖路径的策略循环（和 Python 版同样的价格、同样的规则），盈亏、交易次数、用时
//   jitter N KEEP MODE  每条消息新建一个订单对象并保留最近 KEEP 个，单次处理耗时的分位数
//                       MODE = pool 用预先分配好的环形数组；MODE = heap 每次 new 一个对象、超出就 delete
//   threads K WORK      把同样的计算平分给 K 个线程，总用时
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// 和 Python 版相同的 splitmix64 + Box–Muller
std::vector<double> normals(uint64_t seed, size_t n) {
    std::vector<double> z(n);
    uint64_t s = seed;
    auto next = [&s]() {
        uint64_t x = (s += 0x9E3779B97F4A7C15ULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    const double two53 = std::ldexp(1.0, -53), PI = 3.14159265358979323846;
    for (size_t i = 0; i < n; ++i) {
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * two53;
        const double u2 = static_cast<double>(next() >> 11) * two53;
        z[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
    return z;
}

// 和 Python 的 path_pnl 一模一样的规则；数据是连续存放的 double，循环里没有任何对象分配
void path(size_t n, uint64_t seed) {
    std::vector<double> x = normals(seed, n);
    double acc = 100.0;
    for (double& v : x) v = (acc += v);                 // 价格 = 100 + 累计和（和 np.cumsum 同样的加法顺序）
    const auto t0 = Clock::now();
    const double alpha = 0.02, k = 3.0;
    double m = x[0], entry = 0.0, pnl = 0.0;
    int pos = 0;
    long trades = 0;
    for (size_t i = 1; i < n; ++i) {
        const double p = x[i];
        m += alpha * (p - m);                          // 均线
        if (pos == 0 && p > m + k) { pos = 1; entry = p; ++trades; }   // 突破入场
        else if (pos == 1 && p < entry - k) { pnl += p - entry; pos = 0; }  // 回撤止损
        else if (pos == 1 && p > entry) entry = p;      // 止损线跟着新高上移
    }
    std::printf("path pnl %.6f trades %ld seconds %.6f\n", pnl, trades, seconds_since(t0));
}

void sum(long n) {
    const auto t0 = Clock::now();
    long s = 0;
    for (long i = 0; i < n; ++i) s += i;               // -O2 下编译器会把它向量化，甚至直接换成公式
    std::printf("sum %ld seconds %.6f\n", s, seconds_since(t0));
}

struct OrderObj {                                       // 对应 Python 里的那个小字典
    long id;
    double px;
    int qty, side;
    long ref;
};

void jitter(size_t n, size_t keep, const std::string& mode) {
    std::vector<double> lat(n);
    if (mode == "pool") {
        std::vector<OrderObj> ring(keep);              // 一次性分配好，之后只是覆盖
        for (size_t i = 0; i < n; ++i) {
            const auto t0 = Clock::now();
            ring[i % keep] = OrderObj{static_cast<long>(i), 100.0 + static_cast<double>(i % 7),
                                      static_cast<int>(i % 5), static_cast<int>(i & 1), static_cast<long>(i)};
            lat[i] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
        }
    } else {
        std::deque<std::unique_ptr<OrderObj>> q;       // 每条消息 new 一个对象，超出就 delete 最老的
        for (size_t i = 0; i < n; ++i) {
            const auto t0 = Clock::now();
            q.push_back(std::make_unique<OrderObj>(OrderObj{static_cast<long>(i), 100.0 + static_cast<double>(i % 7),
                                                            static_cast<int>(i % 5), static_cast<int>(i & 1),
                                                            static_cast<long>(i)}));
            if (q.size() > keep) q.pop_front();
            lat[i] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
        }
    }
    std::vector<double> s = lat;
    std::sort(s.begin(), s.end());
    auto pct = [&s](double q) { return s[static_cast<size_t>(q * static_cast<double>(s.size() - 1))]; };
    const long over = std::count_if(lat.begin(), lat.end(), [](double v) { return v > 50000; });
    std::printf("jitter %s p50 %.0f p99 %.0f p999 %.0f max %.0f over50us %ld\n", mode.c_str(), pct(0.5), pct(0.99),
                pct(0.999), s.back(), over);
}

long busy(long n) {                                     // 和 Python 的 busy 一样的计算
    long s = 0;
    for (long i = 0; i < n; ++i) s += i * i % 7;
    return s;
}

void threads(int k, long work) {
    std::vector<long> out(static_cast<size_t>(k));
    const auto t0 = Clock::now();
    std::vector<std::thread> ts;
    for (int j = 0; j < k; ++j) ts.emplace_back([&out, j, k, work] { out[static_cast<size_t>(j)] = busy(work / k); });
    for (auto& t : ts) t.join();                        // C++ 线程没有 GIL，真的同时在多个核上跑
    long total = 0;
    for (long v : out) total += v;
    std::printf("threads %d total %ld seconds %.6f\n", k, total, seconds_since(t0));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "sum") { long n; std::cin >> n; sum(n); }
    else if (mode == "path") { size_t n; uint64_t seed; std::cin >> n >> seed; path(n, seed); }
    else if (mode == "jitter") { size_t n, keep; std::string m; std::cin >> n >> keep >> m; jitter(n, keep, m); }
    else if (mode == "threads") { int k; long work; std::cin >> k >> work; threads(k, work); }
    return 0;
}
