// 第 32 题：可配置的价格阶梯（C++ 版，和 ladder.py 一致）。
// 输入：
//   第一行：K 最高价            （K 个区间）
//   接着 K 行：区间下限 价位       （按下限从小到大）
//   之后每行一条命令：
//     move 价格 n    → 走 n 个价位后的价格，越界输出 out
//     count p q      → p、q 之间（含两端）的价位个数
//     valid 价格     → 1 / 0
//     round 价格 up|down → 取整到合法价位
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using i64 = long long;

// 小数字符串里有几位小数（"0.005" → 3，"10" → 0）
int decimals_of(const string& s) {
    auto dot = s.find('.');
    return dot == string::npos ? 0 : (int)(s.size() - dot - 1);
}

// 把小数字符串精确地换成 "× 10^d" 以后的整数，不经过浮点数："12.3"、d = 3 → 12300
i64 to_units(const string& s, int d) {
    auto dot = s.find('.');
    string ip = dot == string::npos ? s : s.substr(0, dot);
    string fp = dot == string::npos ? "" : s.substr(dot + 1);
    if ((int)fp.size() > d) throw runtime_error("too many decimals: " + s);
    fp.append(d - fp.size(), '0');                       // 小数部分补零到 d 位
    i64 v = 0;
    for (char c : ip + fp) v = v * 10 + (c - '0');       // 整数部分和小数部分拼起来当一个整数读
    return v;
}

class Ladder {
public:
    Ladder(const vector<pair<string, string>>& table, const string& max_price) {
        d_ = decimals_of(max_price);
        for (auto& [a, t] : table) d_ = max({d_, decimals_of(a), decimals_of(t)});
        scale_ = 1;
        for (int i = 0; i < d_; ++i) scale_ *= 10;
        for (auto& [a, t] : table) { lo_.push_back(to_units(a, d_)); tick_.push_back(to_units(t, d_)); }
        max_ = to_units(max_price, d_);
        vector<i64> bounds = lo_;
        bounds.push_back(max_);
        for (size_t i = 0; i < lo_.size(); ++i) {        // 配置检查：递增、价位为正、区间长度是价位的整数倍
            if (tick_[i] <= 0 || bounds[i + 1] <= bounds[i] || (bounds[i + 1] - bounds[i]) % tick_[i] != 0)
                throw runtime_error("bad ladder configuration");
        }
        idx_.push_back(0);                               // idx_[i]：区间 i 的下限是第几个价位
        for (size_t i = 0; i + 1 < lo_.size(); ++i) idx_.push_back(idx_[i] + (lo_[i + 1] - lo_[i]) / tick_[i]);
        max_index_ = idx_.back() + (max_ - lo_.back()) / tick_.back();
    }

    i64 units(const string& s) const { return to_units(s, d_); }

    string fmt(i64 u) const {                            // 整数单位 → 价格字符串
        string ip = to_string(u / scale_), fp = to_string(u % scale_);
        if (d_ == 0) return ip;
        return ip + "." + string(d_ - fp.size(), '0') + fp;
    }

    bool valid(i64 u) const {
        if (u < lo_[0] || u > max_) return false;
        size_t s = seg_of_price(u);
        return (u - lo_[s]) % tick_[s] == 0;
    }

    optional<i64> index(i64 u) const {                   // 合法价格 → 序号
        if (!valid(u)) return nullopt;
        size_t s = seg_of_price(u);
        return idx_[s] + (u - lo_[s]) / tick_[s];
    }

    optional<i64> price_at(i64 i) const {                // 序号 → 价格
        if (i < 0 || i > max_index_) return nullopt;
        size_t s = upper_bound(idx_.begin(), idx_.end(), i) - idx_.begin() - 1;   // 最后一个下限序号 ≤ i 的区间
        return lo_[s] + (i - idx_[s]) * tick_[s];
    }

    optional<i64> move(i64 u, i64 n) const {
        auto i = index(u);
        if (!i) return nullopt;
        return price_at(*i + n);
    }

    optional<i64> count(i64 p, i64 q) const {
        auto a = index(p), b = index(q);
        if (!a || !b) return nullopt;
        return (*a > *b ? *a - *b : *b - *a) + 1;
    }

    i64 round(i64 u, bool up) const {                    // 取整到合法价位
        u = min(max(u, lo_[0]), max_);
        size_t s = seg_of_price(u);
        i64 k = (u - lo_[s]) / tick_[s], r = (u - lo_[s]) % tick_[s];
        i64 down = lo_[s] + k * tick_[s];
        return (!up || r == 0) ? down : min(down + tick_[s], max_);
    }

private:
    size_t seg_of_price(i64 u) const {                   // 最后一个下限 ≤ u 的区间（边界价格算上面的区间）
        return upper_bound(lo_.begin(), lo_.end(), u) - lo_.begin() - 1;
    }
    int d_ = 0;
    i64 scale_ = 1, max_ = 0, max_index_ = 0;
    vector<i64> lo_, tick_, idx_;
};

int main() {
    int K; string mx;
    if (!(cin >> K >> mx)) return 1;
    vector<pair<string, string>> table(K);
    for (auto& [a, t] : table) cin >> a >> t;
    Ladder L(table, mx);
    string cmd;
    while (cin >> cmd) {
        if (cmd == "move") {
            string p; i64 n; cin >> p >> n;
            auto r = L.move(L.units(p), n);
            cout << (r ? L.fmt(*r) : "out") << "\n";
        } else if (cmd == "count") {
            string p, q; cin >> p >> q;
            auto r = L.count(L.units(p), L.units(q));
            cout << (r ? to_string(*r) : "invalid") << "\n";
        } else if (cmd == "valid") {
            string p; cin >> p;
            cout << L.valid(L.units(p)) << "\n";
        } else if (cmd == "round") {
            string p, dir; cin >> p >> dir;
            cout << L.fmt(L.round(L.units(p), dir == "up")) << "\n";
        }
    }
    return 0;
}
