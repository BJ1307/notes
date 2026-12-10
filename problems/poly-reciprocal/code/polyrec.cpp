// 第 82 题：p 的次数不超过 N − 1，p(n) = 1/n（n = 1..N），求 p(X)。C++17，只用标准库。
// 100! 有 158 位，double 和 64 位整数都装不下，所以在模素数 P = 998244353 下做精确的拉格朗日插值：
// 分数 a/b 在模 P 下就是 a·b^(P−2)（费马小定理求逆元）。如果真正的答案是 0，模 P 下也一定是 0。
// 同时用 double 算一遍同样的公式，看浮点数会错成什么样。
// 用法（stdin）：N X   （X 为整数，且 X 不在 1..N 里）
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

constexpr uint64_t P = 998244353;

uint64_t power(uint64_t b, uint64_t e) {                 // 快速幂：b^e mod P
    uint64_t r = 1;
    b %= P;
    while (e) {
        if (e & 1) r = r * b % P;
        b = b * b % P;
        e >>= 1;
    }
    return r;
}
uint64_t inv(uint64_t a) { return power(a, P - 2); }     // 逆元
uint64_t md(int64_t a) { return static_cast<uint64_t>((a % static_cast<int64_t>(P) + static_cast<int64_t>(P)) % static_cast<int64_t>(P)); }

// O(N) 的拉格朗日插值，节点是 1..N：
//   p(X) = Σ_k y_k · ∏_{j≠k}(X − j) / ∏_{j≠k}(k − j)
//   分子 = 全部乘积 / (X − k)；分母 = (k − 1)! · (−1)^{N−k} · (N − k)!
uint64_t lagrange_mod(int N, int64_t X) {
    std::vector<uint64_t> fact(N + 1, 1);
    for (int i = 1; i <= N; ++i) fact[i] = fact[i - 1] * static_cast<uint64_t>(i) % P;
    uint64_t all = 1;
    for (int j = 1; j <= N; ++j) all = all * md(X - j) % P;
    uint64_t total = 0;
    for (int k = 1; k <= N; ++k) {
        uint64_t term = inv(static_cast<uint64_t>(k));                       // y_k = 1/k
        term = term * all % P * inv(md(X - k)) % P;                           // 分子
        term = term * inv(fact[k - 1] * fact[N - k] % P) % P;                 // 分母的绝对值
        if ((N - k) % 2 == 1) term = (P - term) % P;                          // 分母的符号
        total = (total + term) % P;
    }
    return total;
}

double lagrange_double(int N, double X) {                // 同一个公式，用浮点数
    double total = 0;
    for (int k = 1; k <= N; ++k) {
        double term = 1.0 / k;
        for (int j = 1; j <= N; ++j)
            if (j != k) term *= (X - j) / (k - j);
        total += term;
    }
    return total;
}

int main() {
    int N;
    int64_t X;
    std::cin >> N >> X;
    const uint64_t got = lagrange_mod(N, X);
    std::printf("mod_P %llu", static_cast<unsigned long long>(got));
    if (X == N + 1) {                                    // 和公式 (1 − (−1)^N)/(N + 1) 比较
        const uint64_t formula = (N % 2 == 0) ? 0 : 2 * inv(static_cast<uint64_t>(N + 1)) % P;
        std::printf(" formula %llu", static_cast<unsigned long long>(formula));
    }
    std::printf(" double %.6g\n", lagrange_double(N, static_cast<double>(X)));
    return 0;
}
