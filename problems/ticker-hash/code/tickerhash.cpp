// 第 84 题：股票代码 → 64 位整数（C++17，只用标准库，GCC 的 __builtin_bswap64）。
// 用法（stdin 第一行是模式）：
//   encode            之后每行一个代码，输出 pack8（十六进制）、enc37、fnv1a64（十六进制），并检查能还原
//   collide B1 B2 ..  对所有 1–4 个字母的代码，数哈希低 B 位的碰撞对数（FNV-1a 原样 / 混合后）
//   bench N           N 次查找：字符串哈希表、先打包再查整数哈希表、已打包的整数哈希表、稠密编号数组
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// 不超过 8 个字符：按字节拷进 64 位整数，再翻转字节序，让第一个字符落在最高字节（这样整数大小 = 字典序）
// 定长版本：直接读 8 个字节再用掩码清掉超出长度的部分，没有变长的 memcpy 调用。
// 要求 s.data() 之后至少有 8 个可读的字节：std::string 的短字符串缓冲区有 16 个字节，行情协议里的代码字段本来就是定长 8 字节。
uint64_t pack8_fixed(const std::string& s) {
    uint64_t x;
    std::memcpy(&x, s.data(), 8);                                  // 长度是常数 8：编译成一条 8 字节的读
    const uint64_t mask = s.size() >= 8 ? ~0ULL : ((1ULL << (8 * s.size())) - 1);   // 小端：前几个字符在低字节
    return __builtin_bswap64(x & mask);
}

uint64_t pack8(std::string_view s) {
    if (s.size() > 8) throw std::invalid_argument("longer than 8");
    uint64_t x = 0;
    std::memcpy(&x, s.data(), s.size());              // 小端机器上：第一个字符在最低字节
    return __builtin_bswap64(x);                       // 翻过来：第一个字符在最高字节
}

std::string unpack8(uint64_t x) {
    x = __builtin_bswap64(x);
    char buf[9] = {};
    std::memcpy(buf, &x, 8);
    return std::string(buf);                           // 遇到第一个 '\0' 停止
}

constexpr std::string_view ALPHABET = ".0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";   // 按 ASCII 顺序排，编码的大小顺序 = 字典序
constexpr uint64_t BASE = 38;                          // 37 个字符 + "空位"
constexpr int WIDTH37 = 12;                            // 38^12 < 2^64

uint64_t enc37(std::string_view s) {
    if (s.size() > static_cast<size_t>(WIDTH37)) throw std::invalid_argument("longer than 12");
    uint64_t x = 0;
    for (int i = 0; i < WIDTH37; ++i) {
        uint64_t d = 0;
        if (static_cast<size_t>(i) < s.size()) {
            const size_t pos = ALPHABET.find(s[static_cast<size_t>(i)]);
            if (pos == std::string_view::npos) throw std::invalid_argument("bad char");
            d = pos + 1;
        }
        x = x * BASE + d;                              // 38 进制的下一位
    }
    return x;
}

std::string dec37(uint64_t x) {
    char buf[WIDTH37];
    for (int i = WIDTH37 - 1; i >= 0; --i) {
        buf[i] = static_cast<char>(x % BASE);
        x /= BASE;
    }
    std::string s;
    for (char d : buf)
        if (d) s += ALPHABET[static_cast<size_t>(d - 1)];
    return s;
}

uint64_t fnv1a64(std::string_view s) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001B3ULL;                         // 无符号乘法自动模 2^64
    }
    return h;
}

uint64_t mix64(uint64_t h) {                           // splitmix64 的收尾混合
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27; h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

std::vector<std::string> all_tickers(int max_len) {    // 所有 1..max_len 个大写字母的代码，顺序和 Python 相同
    std::vector<std::string> out;
    for (int L = 1; L <= max_len; ++L) {
        std::string s(static_cast<size_t>(L), 'A');
        while (true) {
            out.push_back(s);
            int i = L - 1;                             // 像里程表一样进位
            while (i >= 0 and s[static_cast<size_t>(i)] == 'Z') s[static_cast<size_t>(i--)] = 'A';
            if (i < 0) break;
            ++s[static_cast<size_t>(i)];
        }
    }
    return out;
}

long long collision_pairs(const std::vector<uint64_t>& hs, int bits) {
    std::unordered_map<uint64_t, long long> cnt;
    const uint64_t mask = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1);
    for (uint64_t h : hs) ++cnt[h & mask];
    long long pairs = 0;
    for (const auto& [k, v] : cnt) pairs += v * (v - 1) / 2;
    return pairs;
}

void bench(size_t n) {
    std::vector<std::string> universe;
    uint64_t s = 7;
    auto rnd = [&s]() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s >> 33; };
    std::unordered_map<std::string, int> by_str;
    while (universe.size() < 5000) {                   // 5000 个不重复的 1–5 字母代码
        std::string t(1 + rnd() % 5, ' ');
        for (char& c : t) c = static_cast<char>('A' + rnd() % 26);
        if (by_str.emplace(t, static_cast<int>(universe.size())).second) universe.push_back(t);
    }
    std::unordered_map<uint64_t, int> by_int;
    for (size_t i = 0; i < universe.size(); ++i) by_int.emplace(pack8(universe[i]), static_cast<int>(i));
    std::vector<size_t> pick(n);
    for (auto& p : pick) p = rnd() % universe.size();
    std::vector<std::string> msgs(n);                  // 行情消息里带的是字符串代码
    std::vector<uint64_t> packed(n);                   // 如果入口处就打包好
    for (size_t i = 0; i < n; ++i) { msgs[i] = universe[pick[i]]; packed[i] = pack8(msgs[i]); }
    std::vector<int> dense(universe.size());           // 按编号存的值（这里就是编号本身，方便核对）
    for (size_t i = 0; i < dense.size(); ++i) dense[i] = static_cast<int>(i);
    using clk = std::chrono::steady_clock;
    auto ns = [n](auto d) { return std::chrono::duration<double, std::nano>(d).count() / static_cast<double>(n); };
    long chk[4] = {0, 0, 0, 0};
    auto t0 = clk::now();
    for (size_t i = 0; i < n; ++i) chk[0] += by_str.find(msgs[i])->second;            // 每次对字符串算哈希、比较
    auto t1 = clk::now();
    for (size_t i = 0; i < n; ++i) chk[1] += by_int.find(pack8(msgs[i]))->second;     // 先打包（几条指令）再查整数表
    auto t2 = clk::now();
    for (size_t i = 0; i < n; ++i) chk[2] += by_int.find(packed[i])->second;          // 已经是整数
    auto t3 = clk::now();
    for (size_t i = 0; i < n; ++i) chk[3] += dense[pick[i]];                         // 已经是稠密编号：数组下标
    auto t4b = clk::now();
    long chk4 = 0;
    for (size_t i = 0; i < n; ++i) chk4 += by_int.find(pack8_fixed(msgs[i]))->second;  // 定长打包，再查整数表
    auto t4 = clk::now();
    std::printf("same %d ns_string %.2f ns_pack_then_int %.2f ns_int %.2f ns_dense %.2f ns_pack_fixed %.2f\n",
                static_cast<int>(chk[0] == chk[1] and chk[1] == chk[2] and chk[2] == chk[3] and chk[3] == chk4),
                ns(t1 - t0), ns(t2 - t1), ns(t3 - t2), ns(t4b - t3), ns(t4 - t4b));
}

int main() {
    std::string line;
    std::getline(std::cin, line);
    std::istringstream head(line);
    std::string mode;
    head >> mode;
    if (mode == "encode") {
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            const uint64_t p = pack8(line), e = enc37(line);
            std::printf("%s %016llX %llu %016llX %d\n", line.c_str(), static_cast<unsigned long long>(p), static_cast<unsigned long long>(e),
                        static_cast<unsigned long long>(fnv1a64(line)), static_cast<int>(unpack8(p) == line and dec37(e) == line));
        }
    } else if (mode == "collide") {
        const auto keys = all_tickers(4);
        std::vector<uint64_t> raw, mixed;
        for (const auto& k : keys) { raw.push_back(fnv1a64(k)); mixed.push_back(mix64(raw.back())); }
        for (int b; head >> b;)
            std::printf("bits %d raw %lld mixed %lld\n", b, collision_pairs(raw, b), collision_pairs(mixed, b));
    } else if (mode == "bench") {
        size_t n;
        head >> n;
        bench(n);
    }
    return 0;
}
