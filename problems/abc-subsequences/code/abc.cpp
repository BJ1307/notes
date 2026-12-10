// 第 34 题：数 "abc" 子序列（下标 i < j < k，字符分别是 a、b、c）
// 读入（标准输入）第一个词是模式：
//   all 字符串   ：四种方法各算一遍
//   stream       ：把后面的所有字符一个一个读进来，边读边数（不保存字符串，O(1) 内存）
//   maxcase k    ：k 个 a、k 个 b、k 个 c 排成一串时的答案，演示 64 位整数什么时候不够
//   bench n      ：长度 n 的随机串，比较两种 O(n) 方法的用时

#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using u64 = std::uint64_t;
using u128 = unsigned __int128;   // GCC/Clang 的 128 位无符号整数（不是标准 C++，但常用）

// 方法一：三重循环，O(n^3)
u64 brute(const std::string& s) {
    u64 total = 0;
    const std::size_t n = s.size();
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j)
            for (std::size_t k = j + 1; k < n; ++k)
                if (s[i] == 'a' && s[j] == 'b' && s[k] == 'c') ++total;
    return total;
}

// 方法二（朋友的方法）：每个 b 的贡献 = 前面 a 的个数 × 后面 c 的个数。两个数组，O(n) 时间、O(n) 空间
u64 by_middle(const std::string& s) {
    const std::size_t n = s.size();
    std::vector<u64> a_before(n, 0), c_after(n, 0);
    for (std::size_t j = 1; j < n; ++j) a_before[j] = a_before[j - 1] + (s[j - 1] == 'a');
    for (std::size_t j = n; j-- > 1;) c_after[j - 1] = c_after[j] + (s[j] == 'c');   // 从后往前
    u64 total = 0;
    for (std::size_t j = 0; j < n; ++j)
        if (s[j] == 'b') total += a_before[j] * c_after[j];
    return total;
}

// 方法二'：同一个公式，先数 c 的总数，再扫一遍，O(1) 空间但要扫两遍
u64 by_middle_two_pass(const std::string& s) {
    u64 c_after = 0;
    for (char ch : s) c_after += (ch == 'c');
    u64 a_before = 0, total = 0;
    for (char ch : s) {
        if (ch == 'a') ++a_before;
        else if (ch == 'b') total += a_before * c_after;
        else if (ch == 'c') --c_after;
    }
    return total;
}

// 方法三（面试官的方法）：一次扫描，三个计数器，O(n) 时间、O(1) 空间
u64 counters(const std::string& s) {
    u64 A = 0, AB = 0, ABC = 0;
    for (char ch : s) {
        if (ch == 'a') A += 1;          // 多了一个 "a"
        else if (ch == 'b') AB += A;    // 这个 b 接在前面每一个 a 后面，多了 A 个 "ab"
        else if (ch == 'c') ABC += AB;  // 这个 c 接在前面每一个 "ab" 后面，多了 AB 个 "abc"
    }
    return ABC;
}

std::string to_string_u128(u128 x) {    // 128 位整数没有现成的输出，自己转成十进制
    if (x == 0) return "0";
    std::string out;
    while (x > 0) { out.insert(out.begin(), char('0' + int(x % 10))); x /= 10; }
    return out;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::string mode;
    std::cin >> mode;
    if (mode == "all") {
        std::string s;
        std::cin >> s;
        std::cout << "brute " << (s.size() <= 400 ? std::to_string(brute(s)) : "skip") << '\n'
                  << "by_middle " << by_middle(s) << '\n'
                  << "by_middle_two_pass " << by_middle_two_pass(s) << '\n'
                  << "counters " << counters(s) << '\n';
    } else if (mode == "stream") {
        u64 A = 0, AB = 0, ABC = 0, n = 0;
        char ch;
        while (std::cin.get(ch)) {      // 一个字符一个字符地读，读完就扔，不存整串
            if (ch == 'a') A += 1;
            else if (ch == 'b') AB += A;
            else if (ch == 'c') ABC += AB;
            else if (ch == '\n' || ch == ' ') continue;
            ++n;
        }
        std::cout << "chars " << n << " abc " << ABC << '\n';
    } else if (mode == "maxcase") {
        u64 k;
        std::cin >> k;
        u64 A = 0, AB = 0, ABC = 0;        // 64 位：超过 2^64 会"绕回"（无符号整数溢出是有定义的，取模 2^64）
        u128 A2 = 0, AB2 = 0, ABC2 = 0;    // 128 位：不会溢出
        for (int part = 0; part < 3; ++part) {
            for (u64 i = 0; i < k; ++i) {  // 不真的生成字符串：依次"读到" k 个 a、k 个 b、k 个 c
                if (part == 0) { A += 1; A2 += 1; }
                else if (part == 1) { AB += A; AB2 += A2; }
                else { ABC += AB; ABC2 += AB2; }
            }
        }
        const u64 signed_max = 9223372036854775807ULL;   // long long 能表示的最大值 2^63 - 1
        std::cout << "k " << k << " exact " << to_string_u128(ABC2)
                  << " u64 " << ABC << (u128(ABC) == ABC2 ? " ok" : " WRAPPED")
                  << (ABC2 > signed_max ? " exceeds_long_long" : " fits_long_long") << '\n';
    } else if (mode == "bench") {
        std::size_t n;
        std::cin >> n;
        std::string s(n, 'a');
        u64 x = 88172645463325252ULL;      // xorshift 随机数
        for (auto& ch : s) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; ch = char('a' + x % 4); }   // a/b/c/d
        auto t0 = std::chrono::steady_clock::now();
        u64 r1 = by_middle(s);
        auto t1 = std::chrono::steady_clock::now();
        u64 r2 = counters(s);
        auto t2 = std::chrono::steady_clock::now();
        auto us = [](auto a, auto b) { return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count(); };
        std::cout << "n " << n << " same " << (r1 == r2) << " by_middle_us " << us(t0, t1)
                  << " counters_us " << us(t1, t2) << '\n';
    }
    return 0;
}
