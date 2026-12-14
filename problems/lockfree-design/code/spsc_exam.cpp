// 考场版：单生产者单消费者（SPSC）的无锁环形队列，C++17
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <thread>

template <class T, std::size_t N>                              // N 必须是 2 的幂
class SpscQueue {
    static_assert(N > 0 and (N & (N - 1)) == 0, "N 必须是 2 的幂");
    alignas(64) std::atomic<std::size_t> head{0};              // 下一个要读的位置：只有消费者写
    alignas(64) std::atomic<std::size_t> tail{0};              // 下一个要写的位置：只有生产者写
    T buf[N];

public:
    bool push(const T& v) {                                    // 只能由生产者线程调用
        const std::size_t t = tail.load(std::memory_order_relaxed);
        if (t - head.load(std::memory_order_acquire) == N) return false;   // 满
        buf[t & (N - 1)] = v;                                  // 先写数据
        tail.store(t + 1, std::memory_order_release);          // 再发布
        return true;
    }
    bool pop(T& v) {                                           // 只能由消费者线程调用
        const std::size_t h = head.load(std::memory_order_relaxed);
        if (h == tail.load(std::memory_order_acquire)) return false;        // 空
        v = buf[h & (N - 1)];                                  // 先读数据
        head.store(h + 1, std::memory_order_release);          // 再告诉生产者这个格子可以覆盖了
        return true;
    }
};

int main() {
    SpscQueue<int, 8> q;                                       // 单线程手算：容量 8
    int x = 0;
    for (int i = 0; i < 5; ++i) q.push(i);
    for (int i = 0; i < 3; ++i) q.pop(x);
    int pushed = 0;
    for (int i = 5; i < 12; ++i) pushed += q.push(i);           // 只能再放 6 个，第 7 个返回 false
    std::printf("放 5 个、取 3 个之后再放 7 个：成功 %d 个（容量 8，满了）\n", pushed);
    int got[8], k = 0;
    while (q.pop(got[k])) ++k;
    std::printf("全部取出 %d 个：", k);
    for (int i = 0; i < k; ++i) std::printf("%d ", got[i]);
    std::printf("\n");

    static SpscQueue<long, 1024> q2;                           // 两个线程：生产者放 0..n−1，消费者检查顺序
    const long n = 5'000'000;
    std::thread producer([n] { for (long i = 0; i < n; ++i) while (!q2.push(i)) {} });
    long expect = 0, v = 0;
    bool ok = true;
    while (expect < n) {
        if (q2.pop(v)) {
            if (v != expect) ok = false;
            ++expect;
        }
    }
    producer.join();
    std::printf("两个线程传 %ld 个数：顺序全对、一个不丢：%s\n", n, ok ? "是" : "否");
    return 0;
}
