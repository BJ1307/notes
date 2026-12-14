// 考场版：不超过 8 个字符的代码原样装进 64 位（保序、可还原）；更长的用 FNV-1a 哈希。
// 输入：每行一个代码。输出：代码、打包后的整数（十六进制）、还原的代码、FNV-1a 哈希（十六进制）。
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
using namespace std;

uint64_t pack8(string_view s) {                      // 要求 s.size() <= 8
    uint64_t x = 0;
    memcpy(&x, s.data(), s.size());                  // 字节原样拷进去，没拷到的字节是 0
    return __builtin_bswap64(x);                     // 翻转字节序：第一个字符到最高字节
}

string unpack8(uint64_t x) {
    x = __builtin_bswap64(x);                        // 翻回来：第一个字符回到最低地址
    char buf[9] = {};                                // 多一个字节，保证结尾是 '\0'
    memcpy(buf, &x, 8);
    return string(buf);                              // 遇到第一个 '\0' 就停
}

uint64_t fnv1a64(string_view s) {                    // 任意长度：会有碰撞，登记时要检查
    uint64_t h = 0xCBF29CE484222325ULL;
    for (unsigned char c : s) {
        h ^= c;                                      // 先异或一个字节
        h *= 0x100000001B3ULL;                       // 再乘素数；无符号溢出就是模 2^64
    }
    return h;
}

int main() {
    string s;
    while (cin >> s) {
        if (s.size() <= 8) {
            uint64_t p = pack8(s);
            printf("%s %016llx %s %016llx\n", s.c_str(), (unsigned long long)p, unpack8(p).c_str(), (unsigned long long)fnv1a64(s));
        } else {
            printf("%s - - %016llx\n", s.c_str(), (unsigned long long)fnv1a64(s));
        }
    }
}
