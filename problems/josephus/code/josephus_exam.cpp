// 考场版：约瑟夫环 F(N, k)（从 0 开始，每次删掉前方第 k 个还在的数，m = k + 1）。
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>

using u64 = unsigned long long;
using u128 = unsigned __int128;

u64 F(u64 N, u64 k) {                   // O(N)：F(1) = 0，F(n) = (F(n−1) + m) mod n
    u64 r = 0, m = k + 1;
    for (u64 n = 2; n <= N; ++n) r = (r + m % n) % n;   // 先把 m 对 n 取模，m 很大时也不会溢出
    return r;
}
u64 F1(u64 N) {                         // k = 1：N = 2^a + L 时答案 2L
    u64 top = 1;
    while (top <= N / 2) top <<= 1;     // 不超过 N 的最大的 2 的幂
    return 2 * (N - top);
}
u64 Ffast(u64 N, u64 k) {               // O(k log N)：D ← ⌈m·D/(m−1)⌉，直到 D > (m−1)N
    if (k == 0) return N - 1;           // m = 1：每次删当前的，最后剩 N − 1
    u128 m = k + 1, D = 1;
    while (D <= (m - 1) * N) D = (m * D + m - 2) / (m - 1);
    return u64(m * N - D);
}

int main() {                            // 测试用：每行 N k；不适用的输出 "-"
    u64 N, k;
    while (std::cin >> N >> k) {
        std::string a = N <= 50000000ULL ? std::to_string(F(N, k)) : "-";   // N 太大时不跑 O(N) 递推
        std::string b = k == 1 ? std::to_string(F1(N)) : "-";
        std::printf("%s %s %llu\n", a.c_str(), b.c_str(), Ffast(N, k));
    }
}
