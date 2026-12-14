#include <algorithm>
#include <cstdio>
#include <iostream>
#include <vector>
using namespace std;

long long count_inversions_bit(const vector<int>& a) {
    vector<int> vals(a);
    sort(vals.begin(), vals.end());
    vals.erase(unique(vals.begin(), vals.end()), vals.end());
    int m = (int)vals.size();
    vector<int> tree(m + 1, 0);
    long long c = 0;
    for (size_t seen = 0; seen < a.size(); ++seen) {
        int r = int(lower_bound(vals.begin(), vals.end(), a[seen]) - vals.begin()) + 1;
        long long s = 0;
        for (int i = r; i > 0; i -= i & -i) s += tree[i];
        c += (long long)seen - s;
        for (int i = r; i <= m; i += i & -i) tree[i]++;
    }
    return c;
}

int main() {
    vector<int> a;
    int x;
    while (cin >> x) a.push_back(x);
    printf("%lld\n", count_inversions_bit(a));
    return 0;
}
