// 第 68 题拓展：Vyukov 的有界多生产者多消费者（MPMC）环形队列，C++17
// 每个格子带一个序号 seq，告诉来访者"这个格子现在轮到谁"：
//   seq == pos       ：格子空着，等第 pos 个写者
//   seq == pos + 1   ：格子里有第 pos 个数据，等第 pos 个读者
//   读完以后 seq = pos + N：格子留给转一圈以后的第 pos + N 个写者
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

template <class T, std::size_t N>
class MpmcQueue {
    static_assert(N >= 2 and (N & (N - 1)) == 0, "N 必须是 2 的幂");
    struct Cell {
        std::atomic<std::size_t> seq;
        T data;
    };
    Cell buf_[N];
    alignas(64) std::atomic<std::size_t> enq_{0};      // 下一个写者要抢的位置：所有写者共享
    alignas(64) std::atomic<std::size_t> deq_{0};      // 下一个读者要抢的位置：所有读者共享

public:
    MpmcQueue() {
        for (std::size_t i = 0; i < N; ++i) buf_[i].seq.store(i, std::memory_order_relaxed);
    }
    bool push(const T& v) {
        std::size_t pos = enq_.load(std::memory_order_relaxed);
        for (;;) {
            Cell& c = buf_[pos & (N - 1)];
            const std::size_t seq = c.seq.load(std::memory_order_acquire);
            const std::intptr_t dif = static_cast<std::intptr_t>(seq) - static_cast<std::intptr_t>(pos);
            if (dif == 0) {                            // 格子空着、轮到第 pos 个写者：用 CAS 抢下这个编号
                if (enq_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    c.data = v;
                    c.seq.store(pos + 1, std::memory_order_release);   // 发布：现在轮到第 pos 个读者
                    return true;
                }                                      // 没抢到：pos 已被更新成最新值，重试
            } else if (dif < 0) {
                return false;                          // 这个格子上一圈的数据还没被读走：满了
            } else {
                pos = enq_.load(std::memory_order_relaxed);   // 别的写者已经抢走了 pos：重读
            }
        }
    }
    bool pop(T& v) {
        std::size_t pos = deq_.load(std::memory_order_relaxed);
        for (;;) {
            Cell& c = buf_[pos & (N - 1)];
            const std::size_t seq = c.seq.load(std::memory_order_acquire);
            const std::intptr_t dif = static_cast<std::intptr_t>(seq) - static_cast<std::intptr_t>(pos + 1);
            if (dif == 0) {                            // 格子里有第 pos 个数据：抢下这个编号
                if (deq_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    v = c.data;
                    c.seq.store(pos + N, std::memory_order_release);   // 留给转一圈以后的写者
                    return true;
                }
            } else if (dif < 0) {
                return false;                          // 第 pos 个数据还没写进来：空了
            } else {
                pos = deq_.load(std::memory_order_relaxed);
            }
        }
    }
};
