// 第 68 题：看一看不同内存顺序在 x86-64 上编译成什么指令（g++ -O2 -S）
#include <atomic>

std::atomic<long> x;

void store_relaxed(long v) { x.store(v, std::memory_order_relaxed); }
void store_release(long v) { x.store(v, std::memory_order_release); }
void store_seq_cst(long v) { x.store(v, std::memory_order_seq_cst); }
long load_relaxed() { return x.load(std::memory_order_relaxed); }
long load_acquire() { return x.load(std::memory_order_acquire); }
long load_seq_cst() { return x.load(std::memory_order_seq_cst); }
