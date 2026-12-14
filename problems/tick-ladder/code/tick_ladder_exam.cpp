#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using ll = long long;

class Ladder {
    vector<ll> lo, tick, c;
    ll hi, top;

public:
    Ladder(const vector<ll>& lo_, const vector<ll>& tick_, ll hi_)
        : lo(lo_), tick(tick_), c{0}, hi(hi_) {
        for (size_t i = 0; i < lo.size(); ++i) {
            ll end = i + 1 < lo.size() ? lo[i + 1] : hi;
            if (tick[i] <= 0 || end <= lo[i] || (end - lo[i]) % tick[i] != 0)
                throw invalid_argument("bad config");
            c.push_back(c.back() + (end - lo[i]) / tick[i]);
        }
        top = c.back();
        c.pop_back();
    }

    ll idx(ll p) const {
        if (p < lo.front() || p > hi) throw out_of_range("price out of range");
        size_t s = upper_bound(lo.begin(), lo.end(), p) - lo.begin() - 1;
        if ((p - lo[s]) % tick[s] != 0) throw invalid_argument("not on the price grid");
        return c[s] + (p - lo[s]) / tick[s];
    }

    ll price(ll k) const {
        if (k < 0 || k > top) throw out_of_range("off the ladder");
        size_t s = upper_bound(c.begin(), c.end(), k) - c.begin() - 1;
        return lo[s] + (k - c[s]) * tick[s];
    }

    ll moveBy(ll p, ll n) const { return price(idx(p) + n); }
    ll count(ll p, ll q) const { return llabs(idx(p) - idx(q)) + 1; }
};

int main() {
    size_t K;
    ll hi;
    cin >> K >> hi;
    vector<ll> lo(K), tick(K);
    for (size_t i = 0; i < K; ++i) cin >> lo[i] >> tick[i];
    Ladder L(lo, tick, hi);
    string op;
    ll a, b;
    while (cin >> op >> a >> b) {
        try {
            cout << (op == "M" ? L.moveBy(a, b) : L.count(a, b)) << "\n";
        } catch (const exception& e) {
            cout << "ERR " << e.what() << "\n";
        }
    }
    return 0;
}
