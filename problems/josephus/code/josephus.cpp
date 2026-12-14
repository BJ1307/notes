// 第 90 题：约瑟夫环变体 F(N, k) = J(N, k+1)（C++17，只用标准库）。
// 用法（stdin）：每行 "mode N k"
//   mode = all    四种算法都算一遍并对照（simulate 只在 N ≤ 2e6 时跑）
//   mode = bench  测量 rec / batch / dseq 的耗时（rec 只在 N ≤ 1e9 时跑）
// 输出见 main 里的 printf。
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using u64 = std::uint64_t;
using u128 = unsigned __int128;

// O(N) 递推：J(1) = 0，J(n) = (J(n−1) + m) mod n
u64 f_rec(u64 N, u64 k) {
    const u64 m = k + 1;
    u64 r = 0;
    for (u64 n = 2; n <= N; ++n) r = (r + m) % n;
    return r;
}

// O(k log N) 的批量版本，迭代写法：先往下记住每一层的人数，再往回还原
u64 f_batch(u64 N, u64 k, u64* steps) {
    const u64 m = k + 1;
    std::vector<u64> sizes;
    u64 n = N;
    while (n >= m and n > 1) {
        sizes.push_back(n);
        n -= n / m;                        // 一圈删掉 ⌊n/m⌋ 个
    }
    u64 r = 0;
    for (u64 j = 2; j <= n; ++j) r = (r + m) % j;
    *steps = (n > 0 ? n - 1 : 0) + sizes.size();
    for (auto it = sizes.rbegin(); it != sizes.rend(); ++it) {
        const u64 nn = *it, c = nn / m, tail = nn % m;
        if (r < tail) {
            r += c * m;                    // 落在没被动过的尾巴上
        } else {
            const u64 s = r - tail;
            r = s + s / (m - 1);           // 落在前面被删过的那一段，补回被删的位置
        }
    }
    return r;
}

// 《具体数学》§3.3：D ← ⌈m·D/(m−1)⌉，直到 D > (m−1)N；从 0 编号的答案 = mN − D
u64 f_dseq(u64 N, u64 k, u64* steps) {
    const u128 m = k + 1, limit = (m - 1) * static_cast<u128>(N);
    u128 D = 1;
    u64 cnt = 0;
    while (D <= limit) {
        D = (m * D + m - 2) / (m - 1);     // 整数上取整，128 位防止溢出
        ++cnt;
    }
    *steps = cnt;
    return static_cast<u64>(m * N - D);
}

// 按题意模拟：树状数组记录每个位置是否还在，用二进制倍增找“第 t 个还在的”，O(N log N)
u64 simulate(u64 N, u64 k) {
    const size_t n = N;
    std::vector<int> bit(n + 1, 0);
    for (size_t i = 1; i <= n; ++i) {      // O(n) 建树：每个位置先放 1
        bit[i] += 1;
        const size_t j = i + (i & (~i + 1));
        if (j <= n) bit[j] += bit[i];
    }
    size_t LOG = 1;
    while ((LOG << 1) <= n) LOG <<= 1;
    auto kth = [&](size_t t) {             // 第 t 个（从 1 数）还在的位置，返回从 1 编号的下标
        size_t pos = 0;
        for (size_t step = LOG; step; step >>= 1) {
            if (pos + step <= n and static_cast<size_t>(bit[pos + step]) < t) {
                pos += step;
                t -= bit[pos];
            }
        }
        return pos + 1;
    };
    auto remove = [&](size_t i) {
        for (; i <= n; i += i & (~i + 1)) bit[i] -= 1;
    };
    size_t alive = n, cur = 0;             // cur：当前数在“还在的数”里排第几（从 0 数）
    size_t last = 0;
    while (alive > 1) {
        const size_t t = (cur + k) % alive;
        remove(kth(t + 1));
        --alive;
        cur = t % alive;
    }
    last = kth(1);
    return last - 1;
}

template <class F>
double time_ms(F f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::string mode;
    u64 N, k;
    while (std::cin >> mode >> N >> k) {
        u64 sb = 0, sd = 0;
        if (mode == "all") {
            const u64 b = f_batch(N, k, &sb), d = f_dseq(N, k, &sd);
            const u64 r = f_rec(N, k);
            const long long s = N <= 2000000 ? static_cast<long long>(simulate(N, k)) : -1;
            std::printf("N %llu k %llu rec %llu batch %llu (steps %llu) dseq %llu (steps %llu) simulate %lld\n",
                        (unsigned long long)N, (unsigned long long)k, (unsigned long long)r,
                        (unsigned long long)b, (unsigned long long)sb, (unsigned long long)d,
                        (unsigned long long)sd, s);
        } else {
            volatile u64 sink = 0;
            double tr = -1;
            if (N <= 1000000000ULL) tr = time_ms([&] { sink = f_rec(N, k); });
            u64 rb = 0, rd = 0;
            const double tb = time_ms([&] { for (int i = 0; i < 1000; ++i) rb = f_batch(N, k, &sb); }) / 1000;
            const double td = time_ms([&] { for (int i = 0; i < 1000; ++i) rd = f_dseq(N, k, &sd); }) / 1000;
            std::printf("N %llu k %llu rec_ms %.3f batch_us %.3f dseq_us %.3f answer %llu same %d\n",
                        (unsigned long long)N, (unsigned long long)k, tr, tb * 1000, td * 1000,
                        (unsigned long long)rb, int(rb == rd and (tr < 0 or sink == rb)));
        }
    }
    return 0;
}
