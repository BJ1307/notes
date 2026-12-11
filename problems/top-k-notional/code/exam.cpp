// 考场版（面经要求的 O(N + M log K)，M 是不同 ticker 的个数）：
// 第一遍用哈希表记每个 ticker 成交额最大的那条事件；第二遍用大小为 K 的小顶堆挑前 K 个。
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

struct trading_event { string ticker; int price; int volume; };

vector<trading_event> get_top_trade_events_by_notional(const vector<trading_event>& ev, const size_t K) {
    if (K == 0 || ev.empty()) return {};
    auto val = [&](size_t i) { return static_cast<long long>(ev[i].price) * ev[i].volume; };   // 先转 64 位再乘
    unordered_map<string, size_t> best;                     // ticker → 成交额最大的那条事件的下标
    best.reserve(ev.size());
    for (size_t i = 0; i < ev.size(); ++i) {
        auto [it, fresh] = best.try_emplace(ev[i].ticker, i);
        if (!fresh && val(i) > val(it->second)) it->second = i;   // 只在严格更大时换：并列保留第一次
    }
    auto worse = [&](size_t a, size_t b) {                  // a 比 b 差：成交额小，或相等时 ticker 字典序大
        return val(a) != val(b) ? val(a) < val(b) : ev[a].ticker > ev[b].ticker;
    };
    auto cmp = [&](size_t a, size_t b) { return worse(b, a); };   // 让最差的在堆顶
    priority_queue<size_t, vector<size_t>, decltype(cmp)> heap(cmp);
    for (const auto& kv : best) {
        if (heap.size() < K) heap.push(kv.second);
        else if (worse(heap.top(), kv.second)) { heap.pop(); heap.push(kv.second); }
    }
    vector<trading_event> out;
    for (; !heap.empty(); heap.pop()) out.push_back(ev[heap.top()]);
    reverse(out.begin(), out.end());                        // 从大到小
    return out;
}

int main() {                                                // 测试用：n K，然后 n 行 ticker price volume
    size_t n, K; cin >> n >> K;
    vector<trading_event> ev(n);
    for (auto& e : ev) cin >> e.ticker >> e.price >> e.volume;
    for (auto& e : get_top_trade_events_by_notional(ev, K)) printf("%s %d %d\n", e.ticker.c_str(), e.price, e.volume);
}
