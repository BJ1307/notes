#include <algorithm>
#include <climits>
#include <iostream>
#include <vector>
using namespace std;
using ll = long long;

double median_two(const vector<ll>& a, const vector<ll>& b) {
    if (a.size() > b.size()) return median_two(b, a);
    int m = a.size(), n = b.size();
    int half = (m + n + 1) / 2, lo = 0, hi = m;
    while (lo <= hi) {
        int i = lo + (hi - lo) / 2, j = half - i;
        ll al = i > 0 ? a[i - 1] : LLONG_MIN;
        ll ar = i < m ? a[i] : LLONG_MAX;
        ll bl = j > 0 ? b[j - 1] : LLONG_MIN;
        ll br = j < n ? b[j] : LLONG_MAX;
        if (al > br) hi = i - 1;
        else if (bl > ar) lo = i + 1;
        else if ((m + n) % 2 == 1) return max(al, bl);
        else return (static_cast<double>(max(al, bl)) + min(ar, br)) / 2;
    }
    return 0;
}

int main() {
    cout.precision(15);
    int m, n;
    while (cin >> m) {
        vector<ll> a(m);
        for (auto& x : a) cin >> x;
        cin >> n;
        vector<ll> b(n);
        for (auto& x : b) cin >> x;
        cout << median_two(a, b) << "\n";
    }
    return 0;
}
