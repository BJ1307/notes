// 考场版：可配置的价格阶梯。价格用整数单位（long long），每次查询 O(log K)。
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using ll = long long;

class Ladder {
    vector<ll> lo, tick, c;                            // 区间下限、价位、区间下限的序号
    ll hi, top;
public:
    Ladder(vector<ll> lo_, vector<ll> tick_, ll hi_) : lo(move(lo_)), tick(move(tick_)), c{0}, hi(hi_) {
        for (size_t i = 0; i + 1 < lo.size(); ++i) c.push_back(c.back() + (lo[i + 1] - lo[i]) / tick[i]);
        top = c.back() + (hi - lo.back()) / tick.back();
    }
    ll idx(ll p) const {                               // 合法价格 → 序号
        if (p < lo.front() || p > hi) throw out_of_range("price out of range");
        size_t s = upper_bound(lo.begin(), lo.end(), p) - lo.begin() - 1;   // 边界价格算上面那个区间
        if ((p - lo[s]) % tick[s]) throw invalid_argument("not on the price grid");
        return c[s] + (p - lo[s]) / tick[s];
    }
    ll price(ll k) const {                             // 序号 → 价格
        if (k < 0 || k > top) throw out_of_range("off the ladder");
        size_t s = upper_bound(c.begin(), c.end(), k) - c.begin() - 1;
        return lo[s] + (k - c[s]) * tick[s];
    }
    ll moveBy(ll p, ll n) const { return price(idx(p) + n); }
    ll count(ll p, ll q) const { return llabs(idx(p) - idx(q)) + 1; }
};

int main() {                                           // 测试用：K hi，K 行 lo tick，然后 “M p n” 或 “C p q”
    size_t K; ll hi; cin >> K >> hi;
    vector<ll> lo(K), tk(K);
    for (size_t i = 0; i < K; ++i) cin >> lo[i] >> tk[i];
    Ladder L(lo, tk, hi);
    string op; ll a, b;
    while (cin >> op >> a >> b) {
        try { printf("%lld\n", op == "M" ? L.moveBy(a, b) : L.count(a, b)); }
        catch (const exception&) { printf("ERR\n"); }
    }
}
