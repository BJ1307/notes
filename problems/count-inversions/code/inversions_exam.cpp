#include <cstdio>
#include <iostream>
#include <vector>
using namespace std;

long long go(vector<int>& a, vector<int>& tmp, size_t lo, size_t hi) {
    if (hi - lo < 2) return 0;
    size_t mid = lo + (hi - lo) / 2, i = lo, k = lo;
    long long c = go(a, tmp, lo, mid) + go(a, tmp, mid, hi);
    for (size_t j = mid; j < hi; ++j) {
        while (i < mid && a[i] <= a[j]) tmp[k++] = a[i++];
        c += (long long)(mid - i);
        tmp[k++] = a[j];
    }
    while (i < mid) tmp[k++] = a[i++];
    for (size_t t = lo; t < hi; ++t) a[t] = tmp[t];
    return c;
}

long long count_inversions(vector<int> a) {
    vector<int> tmp(a.size());
    return go(a, tmp, 0, a.size());
}

int main() {
    vector<int> a;
    int x;
    while (cin >> x) a.push_back(x);
    printf("%lld\n", count_inversions(a));
    return 0;
}
