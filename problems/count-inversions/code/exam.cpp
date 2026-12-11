// 考场版：归并排序时顺便数逆序对，O(N log N)。答案最多 N(N−1)/2，用 long long。
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <vector>
using namespace std;

long long go(vector<int>& a, vector<int>& tmp, size_t lo, size_t hi) {
    if (hi - lo < 2) return 0;
    size_t mid = lo + (hi - lo) / 2, i = lo, k = lo;
    long long c = go(a, tmp, lo, mid) + go(a, tmp, mid, hi);
    for (size_t j = mid; j < hi; ++j) {
        while (i < mid && a[i] <= a[j]) tmp[k++] = a[i++];   // 相等不算逆序
        c += mid - i;                                         // 左边剩下的都比 a[j] 大
        tmp[k++] = a[j];
    }
    while (i < mid) tmp[k++] = a[i++];
    copy(tmp.begin() + lo, tmp.begin() + hi, a.begin() + lo);
    return c;
}

long long countInversions(vector<int> a) {                    // 按值传：不改调用者的数组
    vector<int> tmp(a.size());
    return go(a, tmp, 0, a.size());
}

int main() {                                                  // 测试用：读一串数，输出逆序对数
    vector<int> a; int x;
    while (cin >> x) a.push_back(x);
    printf("%lld\n", countInversions(a));
}
