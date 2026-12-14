// 第 68 题：无锁栈（Treiber 栈），C++17，只用标准库。
// 节点放在一个固定数组里（像第 67 题的内存池），用 32 位下标代替指针。
// Tagged = true ：栈顶 = (版本号 << 32) | 下标，每次修改版本号加一，防止 ABA
// Tagged = false：栈顶只有下标（对照组，会被 ABA 骗）
// 用法（stdin 一行）：N T tagged
//   T 个线程各做 N 轮"弹出两个节点 → 先压回第一个 → 再压回第二个"，
//   拿着节点期间检查有没有别的线程也拿着它；最后检查栈里一个不少、一个不重
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <thread>
#include <vector>

constexpr uint32_t kNil = 0xFFFFFFFFu;                 // "没有节点"：相当于空指针

template <bool Tagged>
class Stack {
    struct Node {
        std::atomic<uint32_t> next{kNil};              // 下面一个节点的下标
        std::atomic<int> owner{0};                     // 测试用：哪个线程拿着这个节点（0 表示在栈里）
    };
    std::vector<Node> nodes_;
    alignas(64) std::atomic<uint64_t> top_;            // 栈顶：高 32 位版本号，低 32 位下标

    static uint64_t pack(uint64_t old, uint32_t idx) { // 由旧栈顶和新下标算出新栈顶
        const uint64_t tag = Tagged ? (old >> 32) + 1 : 0;
        return (tag << 32) + idx;                      // 低 32 位原来是 0，加上下标就是把下标放进低 32 位
    }

public:
    explicit Stack(uint32_t n) : nodes_(n), top_(kNil) {
        for (uint32_t i = 0; i < n; ++i) push(i);       // 一开始所有节点都在栈里
    }
    void push(uint32_t i) {
        uint64_t old = top_.load(std::memory_order_relaxed);
        for (;;) {
            nodes_[i].next.store(static_cast<uint32_t>(old), std::memory_order_relaxed);   // 新节点指向旧栈顶
            if (top_.compare_exchange_weak(old, pack(old, i), std::memory_order_release,
                                           std::memory_order_relaxed))
                return;
            // 失败：别人先改了栈顶，old 已被自动更新成最新值，重试
        }
    }
    uint32_t pop() {
        uint64_t old = top_.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t idx = static_cast<uint32_t>(old);
            if (idx == kNil) return kNil;              // 栈空
            const uint32_t nxt = nodes_[idx].next.load(std::memory_order_relaxed);
            if (top_.compare_exchange_weak(old, pack(old, nxt), std::memory_order_acq_rel,
                                           std::memory_order_acquire))
                return idx;
        }
    }
    Node& node(uint32_t i) { return nodes_[i]; }
    uint32_t walk(bool& distinct) {                    // 单线程时调用：沿链表数一遍
        std::vector<char> seen(nodes_.size(), 0);
        distinct = true;
        uint32_t c = 0;
        for (uint32_t i = static_cast<uint32_t>(top_.load()); i != kNil; i = nodes_[i].next.load()) {
            if (seen[i]++) { distinct = false; break; }
            ++c;
        }
        return c;
    }
};

template <bool Tagged>
void stress(long n, int threads) {
    const uint32_t m = 64;                              // 节点少，争抢激烈
    Stack<Tagged> st(m);
    std::atomic<long> conflicts{0}, first{n};          // first：最早在第几轮发现冲突
    auto grab = [&](uint32_t i, int k, long r) {       // 标记"线程 k 拿着 i"；原来已有人拿着就是冲突
        if (i != kNil and st.node(i).owner.exchange(k) != 0) {
            conflicts.fetch_add(1);
            long f = first.load();
            while (r < f and not first.compare_exchange_weak(f, r)) {}   // 记下最小的轮数
        }
    };
    auto give = [&](uint32_t i) {                      // 放回栈里之前先取消标记
        if (i != kNil) { st.node(i).owner.store(0); st.push(i); }
    };
    std::vector<std::thread> ts;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 1; k <= threads; ++k)
        ts.emplace_back([&, k] {
            for (long r = 0; r < n; ++r) {
                const uint32_t a = st.pop();
                grab(a, k, r);
                const uint32_t b = st.pop();
                grab(b, k, r);
                give(a);                               // 先压回 a：栈顶又是 a，但 a 下面已经不是 b 了
                give(b);
            }
        });
    for (auto& t : ts) t.join();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool distinct = false;
    const uint32_t c = st.walk(distinct);
    std::printf("tagged %s threads %d nodes_back %u of %u distinct %s conflicts %ld first_round %ld lock_free %s Mops_per_s %.1f\n",
                Tagged ? "yes" : "no", threads, c, m, distinct ? "yes" : "no", conflicts.load(),
                conflicts.load() ? first.load() : -1L,
                std::atomic<uint64_t>::is_always_lock_free ? "yes" : "no", 4.0 * n * threads / sec / 1e6);
}

int main() {
    long n = 0;
    int t = 0, tagged = 1;
    std::cin >> n >> t >> tagged;
    if (tagged) stress<true>(n, t);
    else stress<false>(n, t);
    return 0;
}
