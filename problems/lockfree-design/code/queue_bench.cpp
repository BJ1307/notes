// 第 68 题拓展：几种队列的吞吐对比，以及 MPMC 队列的多线程压力测试，C++17
// 用法（stdin 一行）：
//   bench n rounds   一个生产者放 0..n−1、一个消费者按顺序取出；每一轮把 6 种队列各跑一次（轮流换起点），
//                    打印每种队列每一轮的吞吐（百万条 / 秒），中位数和比值在 Python 里算；
//                    再把考场版和缓存版各跑 5 次，打印平均每条消息生产者、消费者各读了几次对方的计数器
//   stress m P C     P 个生产者各放 m 个数、C 个消费者一起取，检查每个数恰好取到一次、每个生产者的顺序不乱
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mpmc.hpp"

// 一个线程拥有的那一头：自己的计数器 + 自己缓存的对方计数器 + 重读次数
template <std::size_t Align>
struct alignas(Align) Side {
    std::atomic<std::size_t> pos{0};
    std::size_t other = 0;                             // 上次读到的对方计数器（只有 Cache 版本用）
    long reloads = 0;                                  // 真正去读对方计数器的次数
};

// Cache：要不要缓存对方的计数器；Align：64 表示两头各占一条缓存行，8 表示挤在同一条缓存行
template <class T, std::size_t N, bool Cache, std::size_t Align>
class Spsc {
    Side<Align> tail_;                                 // 生产者那一头
    Side<Align> head_;                                 // 消费者那一头
    alignas(64) T buf_[N];

public:
    bool push(const T& v) {
        const std::size_t t = tail_.pos.load(std::memory_order_relaxed);
        if (not Cache or t - tail_.other == N) {       // 不缓存：每次都读；缓存：看起来满了才读
            tail_.other = head_.pos.load(std::memory_order_acquire);
            ++tail_.reloads;
            if (t - tail_.other == N) return false;
        }
        buf_[t & (N - 1)] = v;
        tail_.pos.store(t + 1, std::memory_order_release);
        return true;
    }
    bool pop(T& v) {
        const std::size_t h = head_.pos.load(std::memory_order_relaxed);
        if (not Cache or h == head_.other) {
            head_.other = tail_.pos.load(std::memory_order_acquire);
            ++head_.reloads;
            if (h == head_.other) return false;
        }
        v = buf_[h & (N - 1)];
        head_.pos.store(h + 1, std::memory_order_release);
        return true;
    }
    long producer_reloads() const { return tail_.reloads; }
    long consumer_reloads() const { return head_.reloads; }
};

template <class T>
class Locked {                                         // 对照：互斥锁 + std::deque
    std::mutex m_;
    std::deque<T> q_;
public:
    bool push(const T& v) { std::lock_guard<std::mutex> g(m_); q_.push_back(v); return true; }
    bool pop(T& v) {
        std::lock_guard<std::mutex> g(m_);
        if (q_.empty()) return false;
        v = q_.front();
        q_.pop_front();
        return true;
    }
};

template <class Q>
double once(long n) {                                  // 返回每秒百万条；顺序不对直接报错退出
    auto q = std::make_unique<Q>();
    const auto t0 = std::chrono::steady_clock::now();
    std::thread producer([&q, n] { for (long i = 0; i < n; ++i) while (not q->push(i)) {} });
    long expect = 0, v = 0;
    while (expect < n)
        if (q->pop(v)) {
            if (v != expect) { std::printf("order error\n"); std::exit(1); }
            ++expect;
        }
    producer.join();
    return n / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 1e6;
}

template <class Q>
void reload_rate(const char* name, long n, int reps) { // 平均每条消息，生产者和消费者各读了几次对方的计数器
    for (int r = 0; r < reps; ++r) {
        auto q = std::make_unique<Q>();
        std::thread producer([&q, n] { for (long i = 0; i < n; ++i) while (not q->push(i)) {} });
        long got = 0, v = 0;
        while (got < n) got += q->pop(v);
        producer.join();
        std::printf("%s %d %.4f %.4f\n", name, r, static_cast<double>(q->producer_reloads()) / n,
                    static_cast<double>(q->consumer_reloads()) / n);
    }
}

void stress(long m, int P, int C) {
    auto q = std::make_unique<MpmcQueue<long, 256>>();
    std::vector<std::atomic<unsigned char>> seen(m * P);
    for (auto& s : seen) s.store(0);
    std::atomic<long> taken{0}, order_errors{0};
    std::vector<std::thread> ts;
    for (int p = 0; p < P; ++p)                        // 生产者 p 放 p·m, p·m + 1, …, p·m + m − 1
        ts.emplace_back([&, p] { for (long i = 0; i < m; ++i) while (not q->push(p * m + i)) {} });
    for (int c = 0; c < C; ++c)
        ts.emplace_back([&] {
            std::vector<long> last(P, -1);             // 这个消费者从每个生产者那里最近取到的编号
            long v = 0;
            while (taken.load() < m * P) {
                if (not q->pop(v)) continue;
                taken.fetch_add(1);
                seen[v].fetch_add(1);
                const int p = static_cast<int>(v / m);
                if (v % m <= last[p]) order_errors.fetch_add(1);   // 同一个生产者的数必须越来越大
                last[p] = v % m;
            }
        });
    for (auto& t : ts) t.join();
    long once_cnt = 0;
    for (auto& s : seen) once_cnt += (s.load() == 1);
    std::printf("stress producers %d consumers %d items %ld exactly_once %ld order_errors %ld\n", P, C, m * P,
                once_cnt, order_errors.load());
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "bench") {
        long n = 0;
        int rounds = 0;
        std::cin >> n >> rounds;
        using F = double (*)(long);
        const std::vector<std::pair<const char*, F>> qs = {
            {"mutex_deque", once<Locked<long>>},
            {"mpmc_1p1c", once<MpmcQueue<long, 1024>>},
            {"spsc_plain_shared_line", once<Spsc<long, 1024, false, 8>>},
            {"spsc_plain_padded", once<Spsc<long, 1024, false, 64>>},
            {"spsc_cached_shared_line", once<Spsc<long, 1024, true, 8>>},
            {"spsc_cached_padded", once<Spsc<long, 1024, true, 64>>},
        };
        const int k = static_cast<int>(qs.size());
        for (int r = 0; r < rounds; ++r)
            for (int j = 0; j < k; ++j) {              // 第 r 轮从第 r mod k 种开始，避免谁总排第一
                const auto& q = qs[(r + j) % k];
                std::printf("%d %s %.2f\n", r, q.first, q.second(n));
            }
        reload_rate<Spsc<long, 1024, false, 64>>("reloads_plain", n, 5);
        reload_rate<Spsc<long, 1024, true, 64>>("reloads_cached", n, 5);
    } else if (mode == "stress") {
        long m = 0;
        int P = 0, C = 0;
        std::cin >> m >> P >> C;
        stress(m, P, C);
    }
    return 0;
}
