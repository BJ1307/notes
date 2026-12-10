// 第 65 题：按成交额取 top K 个不重复的 ticker（同一个 ticker 取最大值），C++17。
// 用法（stdin）：
//   solve：第一行 "solve n K"，之后 n 行 "ticker price volume"，输出前 K 名（ticker price volume notional）
//   bench N U K SEED：随机生成 N 条事件、U 个不同的 ticker，比较两种做法的用时，并确认结果相同
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct trading_event {
    std::string ticker;
    int price;
    int volume;
};

// 成交额：先把 price 转成 long long 再乘。int × int 的结果还是 int，最大约 2.1e9，
// 两个接近 INT_MAX 的数相乘会溢出（有符号溢出在 C++ 里是未定义行为）；long long 最大约 9.2e18 > INT_MAX² ≈ 4.6e18。
inline long long notional(const trading_event& e) { return static_cast<long long>(e.price) * e.volume; }

// 排名：成交额大的好；一样大时 ticker 字典序小的好。Worse(a, b) == true 表示 a 比 b 差，
// 这样 std::set 的 begin() 就是榜上最差的那个，也就是"门槛"。
struct Key {
    long long v;
    std::string t;
};
struct Worse {
    bool operator()(const Key& a, const Key& b) const {
        if (a.v != b.v) return a.v < b.v;
        return a.t > b.t;
    }
};

// 面试提示里的做法：有序集合存当前前 K 名，哈希表记录"在榜上的 ticker → 它的成交额和事件下标"
std::vector<trading_event> get_top_trade_events_by_notional(const std::vector<trading_event>& trade_events, const size_t K) {
    if (K == 0) return {};
    std::set<Key, Worse> board;                                        // 从差到好
    std::unordered_map<std::string, std::pair<long long, size_t>> inside;
    inside.reserve(K * 2);
    for (size_t i = 0; i < trade_events.size(); ++i) {
        const trading_event& e = trade_events[i];
        const long long v = notional(e);
        auto it = inside.find(e.ticker);
        if (it != inside.end()) {                                      // 1. 已经在榜上：只有更大才更新
            if (v > it->second.first) {
                board.erase(Key{it->second.first, e.ticker});
                board.insert(Key{v, e.ticker});
                it->second = {v, i};
            }
        } else if (board.size() < K) {                                 // 2. 榜没满：直接上榜
            board.insert(Key{v, e.ticker});
            inside.emplace(e.ticker, std::make_pair(v, i));
        } else if (Worse{}(*board.begin(), Key{v, e.ticker})) {        // 3. 比门槛好：挤掉门槛
            inside.erase(board.begin()->t);
            board.erase(board.begin());
            board.insert(Key{v, e.ticker});
            inside.emplace(e.ticker, std::make_pair(v, i));
        }                                                              // 4. 否则忽略
    }
    std::vector<trading_event> out;
    out.reserve(board.size());
    for (auto it = board.rbegin(); it != board.rend(); ++it)          // 从好到差输出
        out.push_back(trade_events[inside.at(it->t).second]);
    return out;
}

// 另一种做法：第一遍哈希表记每个 ticker 的最大值，第二遍用大小为 K 的堆
std::vector<trading_event> top_two_pass(const std::vector<trading_event>& ev, const size_t K) {
    if (K == 0) return {};
    std::unordered_map<std::string, size_t> best;                      // ticker → 最大值那条事件的下标
    for (size_t i = 0; i < ev.size(); ++i) {
        auto [it, fresh] = best.try_emplace(ev[i].ticker, i);
        if (!fresh && notional(ev[i]) > notional(ev[it->second])) it->second = i;
    }
    auto better = [&ev](size_t a, size_t b) {                          // a 比 b 好
        const long long va = notional(ev[a]), vb = notional(ev[b]);
        return va != vb ? va > vb : ev[a].ticker < ev[b].ticker;
    };
    std::priority_queue<size_t, std::vector<size_t>, decltype(better)> heap(better);   // 堆顶是最差的
    for (const auto& kv : best) {
        heap.push(kv.second);
        if (heap.size() > K) heap.pop();
    }
    std::vector<trading_event> out;
    while (!heap.empty()) { out.push_back(ev[heap.top()]); heap.pop(); }
    std::reverse(out.begin(), out.end());
    return out;
}

void print(const std::vector<trading_event>& r) {
    for (const auto& e : r) std::printf("%s %d %d %lld\n", e.ticker.c_str(), e.price, e.volume, notional(e));
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "solve") {
        size_t n, K;
        std::cin >> n >> K;
        std::vector<trading_event> ev(n);
        for (auto& e : ev) std::cin >> e.ticker >> e.price >> e.volume;
        print(get_top_trade_events_by_notional(ev, K));
    } else if (mode == "bench") {
        size_t N, U, K;
        uint64_t seed;
        std::cin >> N >> U >> K >> seed;
        std::vector<trading_event> ev(N);
        uint64_t s = seed;
        auto next = [&s]() {                                           // splitmix64
            uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (auto& e : ev) {
            e.ticker = "T" + std::to_string(next() % U);
            e.price = static_cast<int>(1 + next() % 100000);
            e.volume = static_cast<int>(1 + next() % 10000);
        }
        auto t0 = std::chrono::steady_clock::now();
        auto a = get_top_trade_events_by_notional(ev, K);
        auto t1 = std::chrono::steady_clock::now();
        auto b = top_two_pass(ev, K);
        auto t2 = std::chrono::steady_clock::now();
        bool same = a.size() == b.size();
        for (size_t i = 0; same && i < a.size(); ++i) same = a[i].ticker == b[i].ticker && notional(a[i]) == notional(b[i]);
        std::printf("bench streaming_ms %.1f two_pass_ms %.1f same %s top %s %lld\n",
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count(), same ? "yes" : "no",
                    a.empty() ? "-" : a[0].ticker.c_str(), a.empty() ? 0LL : notional(a[0]));
    }
    return 0;
}
