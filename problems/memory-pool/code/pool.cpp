// 第 67 题：用户态的固定大小内存池（C++17，只用标准库）。
// 思路：一次向系统要一大块内存（chunk），切成同样大小的格子（slot）；空着的格子用"空闲链表"串起来——
// 链表的指针就存在空格子自己身上（侵入式），不需要额外内存。分配 = 取链表头，释放 = 挂回链表头，都是 O(1)。
// 用法（stdin 一行）：
//   demo                 打印分配、释放、再分配时用到的格子编号，看空闲链表怎么工作
//   stress N SEED        随机分配 / 释放 N 次，每个对象写上自己的编号，释放前检查没被别人改过
//   bench N LIVE         始终保持 LIVE 个活着的对象，每轮释放一个、分配一个，比较 new/delete 和内存池的单次耗时
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

template <class T, size_t SlotsPerChunk = 4096>
class FixedPool {
    union Slot {                                     // 一个格子：空着时存"下一个空格子"，被用时存 T
        Slot* next;
        alignas(T) unsigned char storage[sizeof(T)];
    };
    std::vector<std::unique_ptr<Slot[]>> chunks_;   // 向系统要来的大块，池子析构时一起归还
    Slot* free_ = nullptr;                          // 空闲链表的头
    size_t live_ = 0;

    void grow() {                                   // 空闲链表空了：再要一块，把它的格子串进链表
        chunks_.emplace_back(new Slot[SlotsPerChunk]);
        Slot* c = chunks_.back().get();
        for (size_t i = 0; i + 1 < SlotsPerChunk; ++i) c[i].next = &c[i + 1];
        c[SlotsPerChunk - 1].next = free_;
        free_ = c;
    }

public:
    FixedPool() = default;
    FixedPool(const FixedPool&) = delete;            // 池子不能复制（复制后两个池子会管同一块内存）
    FixedPool& operator=(const FixedPool&) = delete;

    void* allocate() {                              // O(1)：取链表头
        if (!free_) grow();
        Slot* s = free_;
        free_ = s->next;
        ++live_;
        return s->storage;
    }
    void deallocate(void* p) noexcept {             // O(1)：挂回链表头（后进先出，刚释放的格子还在缓存里）
        Slot* s = reinterpret_cast<Slot*>(p);
        s->next = free_;
        free_ = s;
        --live_;
    }
    template <class... Args>
    T* create(Args&&... args) {                     // 分配 + 在这块内存上构造对象（placement new）
        return new (allocate()) T(std::forward<Args>(args)...);
    }
    void destroy(T* p) noexcept {                   // 调用析构函数 + 归还格子
        p->~T();
        deallocate(p);
    }
    size_t live() const { return live_; }
    size_t capacity() const { return chunks_.size() * SlotsPerChunk; }
    // 给演示用：一个指针在第一块里是第几个格子
    long slot_index(const void* p) const {
        const Slot* base = chunks_.empty() ? nullptr : chunks_.front().get();
        return static_cast<long>(reinterpret_cast<const Slot*>(p) - base);
    }
};

struct Order {                                       // 交易系统里典型的小对象
    uint64_t id;
    int64_t price;
    int32_t qty;
    int32_t side;
    uint64_t check;                                  // 测试用：等于 id * 31
    Order(uint64_t i, int64_t p, int32_t q, int32_t s) : id(i), price(p), qty(q), side(s), check(i * 31) {}
};

uint64_t g_state;
uint64_t next_rand() {                               // splitmix64
    uint64_t z = (g_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void demo() {
    FixedPool<Order, 8> pool;                        // 每块 8 个格子，方便看
    std::printf("sizeof(Order) = %zu 字节；每个格子也是这么大\n", sizeof(Order));
    Order* a = pool.create(1, 100, 5, 1);
    Order* b = pool.create(2, 101, 3, -1);
    Order* c = pool.create(3, 102, 7, 1);
    std::printf("分配 a、b、c：格子 %ld、%ld、%ld\n", pool.slot_index(a), pool.slot_index(b), pool.slot_index(c));
    pool.destroy(b);
    std::printf("释放 b：格子 %ld 回到空闲链表的头上\n", pool.slot_index(b));
    Order* d = pool.create(4, 103, 1, 1);
    std::printf("再分配 d：拿到格子 %ld（就是 b 刚还回来的那个）\n", pool.slot_index(d));
    pool.destroy(a);
    pool.destroy(c);
    Order* e = pool.create(5, 104, 2, -1);
    Order* f = pool.create(6, 105, 2, -1);
    std::printf("释放 a、c 后再分配 e、f：格子 %ld、%ld（后进先出：先拿到最后还的 c）\n", pool.slot_index(e), pool.slot_index(f));
    std::printf("活着 %zu 个，容量 %zu 个\n", pool.live(), pool.capacity());
    pool.destroy(d); pool.destroy(e); pool.destroy(f);
}

void stress(long n, uint64_t seed) {
    g_state = seed;
    FixedPool<Order> pool;
    std::vector<Order*> alive;
    uint64_t next_id = 1;
    long bad = 0;
    size_t peak = 0;
    for (long k = 0; k < n; ++k) {
        if (alive.empty() || next_rand() % 100 < 55) {
            alive.push_back(pool.create(next_id, 100, 1, 1));
            ++next_id;
        } else {
            const size_t j = next_rand() % alive.size();
            Order* o = alive[j];
            if (o->check != o->id * 31) ++bad;       // 如果两个对象共用了一个格子，这里会被改坏
            pool.destroy(o);
            alive[j] = alive.back();
            alive.pop_back();
        }
        peak = std::max(peak, alive.size());
    }
    for (Order* o : alive) { if (o->check != o->id * 31) ++bad; pool.destroy(o); }
    std::printf("stress ops %ld peak_live %zu capacity %zu corrupted %ld live_after %zu\n", n, peak, pool.capacity(), bad, pool.live());
}

template <class Alloc, class Free>
std::vector<double> run_bench(long n, size_t live, Alloc alloc, Free release) {
    std::vector<Order*> ring(live);
    for (size_t i = 0; i < live; ++i) ring[i] = alloc(i);
    std::vector<double> lat(static_cast<size_t>(n));
    g_state = 7;
    for (long k = 0; k < n; ++k) {
        const size_t j = next_rand() % live;         // 随机释放一个、再分配一个（订单随机地被撤、被新的取代）
        const auto t0 = std::chrono::steady_clock::now();
        release(ring[j]);
        ring[j] = alloc(static_cast<size_t>(k));
        lat[static_cast<size_t>(k)] = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    }
    for (Order* o : ring) release(o);
    std::sort(lat.begin(), lat.end());
    return lat;
}

void bench(long n, size_t live) {
    {                                                // 先量一下计时本身要多久（两次读时钟之间什么也不做）
        std::vector<double> e(static_cast<size_t>(n));
        for (auto& v : e) {
            const auto t0 = std::chrono::steady_clock::now();
            v = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(e.begin(), e.end());
        std::printf("bench clock_overhead p50 %.0f\n", e[e.size() / 2]);
    }
    auto report = [](const char* name, const std::vector<double>& s) {
        auto q = [&s](double p) { return s[static_cast<size_t>(p * static_cast<double>(s.size() - 1))]; };
        double mean = 0;
        for (double v : s) mean += v;
        mean /= static_cast<double>(s.size());
        std::printf("bench %s mean %.1f p50 %.0f p99 %.0f p999 %.0f max %.0f\n", name, mean, q(0.5), q(0.99), q(0.999), s.back());
    };
    report("new_delete", run_bench(n, live, [](size_t i) { return new Order(i, 100, 1, 1); }, [](Order* o) { delete o; }));
    FixedPool<Order> pool;
    report("pool", run_bench(n, live, [&pool](size_t i) { return pool.create(i, 100, 1, 1); }, [&pool](Order* o) { pool.destroy(o); }));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "demo") demo();
    else if (mode == "stress") { long n; uint64_t s; std::cin >> n >> s; stress(n, s); }
    else if (mode == "bench") { long n; size_t live; std::cin >> n >> live; bench(n, live); }
    return 0;
}
