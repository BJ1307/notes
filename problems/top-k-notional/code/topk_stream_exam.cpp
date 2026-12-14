// 考场版（只能扫一遍、额外内存只给 O(K) 时）：有序集合当排行榜，O(N log K)
#include <cstdio>
#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

struct trading_event { string ticker; int price; int volume; };

vector<trading_event> get_top_trade_events_by_notional(const vector<trading_event>& ev, const size_t K) {
    if (K == 0) return {};
    using Key = pair<long long, string>;                          // (成交额, ticker)
    auto worse = [](const Key& a, const Key& b) {                 // a 比 b 差
        return a.first != b.first ? a.first < b.first : a.second > b.second;
    };
    set<Key, decltype(worse)> board(worse);                       // begin() 是门槛（最差的那个）
    unordered_map<string, pair<long long, size_t>> in;           // 在榜上的 ticker → (成交额, 事件下标)
    for (size_t i = 0; i < ev.size(); ++i) {
        const long long v = static_cast<long long>(ev[i].price) * ev[i].volume;   // 先转再乘
        const string& t = ev[i].ticker;
        if (auto it = in.find(t); it != in.end()) {               // 已经在榜上：更大才更新
            if (v > it->second.first) {
                board.erase(Key{it->second.first, t});
                board.insert(Key{v, t});
                it->second = {v, i};
            }
        } else if (board.size() < K) {                            // 榜没满：直接上榜
            board.insert(Key{v, t});
            in[t] = {v, i};
        } else if (worse(*board.begin(), Key{v, t})) {            // 比门槛好：挤掉门槛
            in.erase(board.begin()->second);
            board.erase(board.begin());
            board.insert(Key{v, t});
            in[t] = {v, i};
        }
    }
    vector<trading_event> out;
    for (auto it = board.rbegin(); it != board.rend(); ++it) out.push_back(ev[in[it->second].second]);
    return out;
}

int main() {                                                     // 测试用：n K，然后 n 行 ticker price volume
    size_t n, K;
    cin >> n >> K;
    vector<trading_event> ev(n);
    for (auto& e : ev) cin >> e.ticker >> e.price >> e.volume;
    for (const auto& e : get_top_trade_events_by_notional(ev, K)) printf("%s %d %d\n", e.ticker.c_str(), e.price, e.volume);
    return 0;
}
