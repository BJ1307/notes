// 第 68 题：无锁数据结构（C++17，只用标准库）。
//   SpscRing     单生产者单消费者的环形队列：交易系统里线程之间传消息最常用的结构
//   TaggedStack  无锁栈（Treiber 栈），栈顶用"版本号 + 下标"打包成一个 64 位整数，防止 ABA 问题
// 用法（stdin 一行）：
//   spsc N        生产者依次放入 0..N−1，消费者取出并检查顺序；和"互斥锁 + std::deque"比吞吐
//   stack N T     T 个线程各做 N 次"弹出一个节点 → 检查没有别人同时拿着它 → 压回去"，最后检查一个不少、一个不重
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr size_t kCacheLine = 64;   // 一条缓存行的大小：两个线程各自频繁写的变量要放在不同的缓存行上（防伪共享）

// ---------------- 单生产者单消费者环形队列 ----------------
template <class T, size_t N>
class SpscRing {
    static_assert((N & (N - 1)) == 0, "容量必须是 2 的幂，这样取模可以换成按位与");
    alignas(kCacheLine) std::atomic<size_t> head_{0};   // 下一个要读的位置：只有消费者写
    alignas(kCacheLine) size_t tail_cache_ = 0;         // 消费者自己记住的 tail，少读一次共享变量
    alignas(kCacheLine) std::atomic<size_t> tail_{0};   // 下一个要写的位置：只有生产者写
    alignas(kCacheLine) size_t head_cache_ = 0;         // 生产者自己记住的 head
    alignas(kCacheLine) T buf_[N];

public:
    bool push(const T& v) {                             // 只能由生产者线程调用
        const size_t t = tail_.load(std::memory_order_relaxed);   // 自己写的变量，自己读不需要同步
        if (t - head_cache_ == N) {                     // 看起来满了：重新读一次真实的 head
            head_cache_ = head_.load(std::memory_order_acquire);
            if (t - head_cache_ == N) return false;     // 真的满了
        }
        buf_[t & (N - 1)] = v;                          // 先写数据
        tail_.store(t + 1, std::memory_order_release);  // 再发布：release 保证消费者看到新 tail 时也看得到数据
        return true;
    }
    bool pop(T& v) {                                    // 只能由消费者线程调用
        const size_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_cache_) {                         // 看起来空了：重新读一次真实的 tail
            tail_cache_ = tail_.load(std::memory_order_acquire);   // acquire 和生产者的 release 配对
            if (h == tail_cache_) return false;
        }
        v = buf_[h & (N - 1)];                          // 读数据
        head_.store(h + 1, std::memory_order_release);  // 告诉生产者这个格子可以再用了
        return true;
    }
};

// 对照：互斥锁 + std::deque
template <class T>
class LockedQueue {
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
double run_queue(Q& q, uint64_t n, bool& ok) {
    const auto t0 = std::chrono::steady_clock::now();
    std::thread producer([&q, n] {
        for (uint64_t i = 0; i < n; ++i)
            while (!q.push(i)) {}                       // 满了就原地重试（忙等）
    });
    uint64_t expect = 0, v = 0;
    ok = true;
    while (expect < n) {
        if (q.pop(v)) {
            if (v != expect) ok = false;                // 必须按放入的顺序、一个不丢
            ++expect;
        }
    }
    producer.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void spsc(uint64_t n) {
    auto ring = std::make_unique<SpscRing<uint64_t, 1024>>();
    bool ok1 = false, ok2 = false;
    const double t1 = run_queue(*ring, n, ok1);
    LockedQueue<uint64_t> lq;
    const double t2 = run_queue(lq, n, ok2);
    std::printf("spsc ring_Mmsg_per_s %.1f order_ok %s locked_Mmsg_per_s %.1f order_ok %s\n", n / t1 / 1e6,
                ok1 ? "yes" : "no", n / t2 / 1e6, ok2 ? "yes" : "no");
}

// ---------------- 带版本号的无锁栈 ----------------
// 节点放在一个固定数组里（像第 67 题的内存池），用下标代替指针；栈顶 = (版本号 << 32) | 下标
class TaggedStack {
    static constexpr uint32_t kNil = 0xFFFFFFFFu;
    struct Node {
        std::atomic<uint32_t> next{kNil};
        std::atomic<int> owner{0};                     // 测试用：谁拿着这个节点
    };
    std::vector<Node> nodes_;
    alignas(kCacheLine) std::atomic<uint64_t> top_;

    static uint64_t pack(uint32_t tag, uint32_t idx) { return (static_cast<uint64_t>(tag) << 32) | idx; }

public:
    explicit TaggedStack(uint32_t n) : nodes_(n), top_(pack(0, kNil)) {
        for (uint32_t i = 0; i < n; ++i) push(i);       // 一开始所有节点都在栈里
    }
    void push(uint32_t i) {
        uint64_t old = top_.load(std::memory_order_relaxed);
        for (;;) {
            nodes_[i].next.store(static_cast<uint32_t>(old), std::memory_order_relaxed);   // 新节点指向旧栈顶
            const uint64_t neu = pack(static_cast<uint32_t>(old >> 32) + 1, i);           // 版本号 +1
            if (top_.compare_exchange_weak(old, neu, std::memory_order_release, std::memory_order_relaxed)) return;
            // 失败：别人先改了栈顶，old 已被更新为最新值，重试
        }
    }
    uint32_t pop() {
        uint64_t old = top_.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t idx = static_cast<uint32_t>(old);
            if (idx == kNil) return kNil;
            const uint32_t nxt = nodes_[idx].next.load(std::memory_order_relaxed);
            const uint64_t neu = pack(static_cast<uint32_t>(old >> 32) + 1, nxt);
            // 只有栈顶的"下标和版本号"都没变才成功：即使下标又变回 idx（ABA），版本号也不一样了
            if (top_.compare_exchange_weak(old, neu, std::memory_order_acq_rel, std::memory_order_acquire)) return idx;
        }
    }
    Node& node(uint32_t i) { return nodes_[i]; }
    size_t count_and_check(bool& distinct) {           // 单线程时调用：沿链表走一遍
        std::vector<char> seen(nodes_.size(), 0);
        distinct = true;
        size_t c = 0;
        for (uint32_t i = static_cast<uint32_t>(top_.load()); i != kNil; i = nodes_[i].next.load()) {
            if (seen[i]++) { distinct = false; break; }
            ++c;
        }
        return c;
    }
};

void stack_test(long n, int threads) {
    const uint32_t m = 64;                              // 节点少一点，争抢更激烈
    TaggedStack st(m);
    std::atomic<long> conflicts{0}, empties{0};
    std::vector<std::thread> ts;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 1; k <= threads; ++k)
        ts.emplace_back([&, k] {
            for (long r = 0; r < n; ++r) {
                const uint32_t i = st.pop();
                if (i == 0xFFFFFFFFu) { empties.fetch_add(1); continue; }
                if (st.node(i).owner.exchange(k) != 0) conflicts.fetch_add(1);   // 别人也拿着它？
                st.node(i).owner.store(0);
                st.push(i);
            }
        });
    for (auto& t : ts) t.join();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool distinct = false;
    const size_t c = st.count_and_check(distinct);
    std::printf("stack threads %d ops %ld nodes_back %zu of %u distinct %s conflicts %ld lock_free %s Mops_per_s %.1f\n", threads,
                n * threads, c, m, distinct ? "yes" : "no", conflicts.load(),
                std::atomic<uint64_t>::is_always_lock_free ? "yes" : "no", 2.0 * n * threads / sec / 1e6);
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "spsc") { uint64_t n; std::cin >> n; spsc(n); }
    else if (mode == "stack") { long n; int t; std::cin >> n >> t; stack_test(n, t); }
    return 0;
}
