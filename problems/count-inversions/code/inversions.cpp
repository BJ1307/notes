// 数逆序对：i < j 且 a[i] > a[j] 的下标对有多少个。
// count_inversions：归并排序，边排序边数，O(n log n)；count_inversions_bit：树状数组 + 坐标压缩，O(n log n)。
#include <algorithm>
#include <cstdio>
#include <vector>
using namespace std;

// 把 a[lo, hi) 排好序，返回这一段内部的逆序对个数。buf 是和 a 一样长的临时数组。
long long sort_count(vector<long long>& a, vector<long long>& buf, int lo, int hi) {
    if (hi - lo <= 1) return 0;
    int mid = lo + (hi - lo) / 2;
    long long inv = sort_count(a, buf, lo, mid) + sort_count(a, buf, mid, hi);
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi) {
        if (a[i] <= a[j]) {
            buf[k++] = a[i++];            // 左边的不比右边大：不构成逆序
        } else {
            buf[k++] = a[j++];            // 右边的严格更小：比左半剩下的 mid - i 个都小
            inv += mid - i;
        }
    }
    while (i < mid) buf[k++] = a[i++];    // 接上没用完的一半
    while (j < hi) buf[k++] = a[j++];
    copy(buf.begin() + lo, buf.begin() + hi, a.begin() + lo);
    return inv;
}

long long count_inversions(vector<long long> a) {     // 按值传入：排的是副本，调用方的数组不变
    vector<long long> buf(a.size());
    return sort_count(a, buf, 0, (int)a.size());
}

long long count_inversions_bit(const vector<long long>& a) {
    vector<long long> vals(a);                          // 坐标压缩：排序、去重，名次 = 在 vals 里的下标 + 1
    sort(vals.begin(), vals.end());
    vals.erase(unique(vals.begin(), vals.end()), vals.end());
    int m = (int)vals.size();
    vector<int> tree(m + 1, 0);
    long long inv = 0;
    for (size_t seen = 0; seen < a.size(); ++seen) {
        int r = int(lower_bound(vals.begin(), vals.end(), a[seen]) - vals.begin()) + 1;
        long long s = 0;
        for (int i = r; i > 0; i -= i & -i) s += tree[i];   // 之前出现过、值 <= a[seen] 的个数
        inv += (long long)seen - s;                          // 之前出现过、值严格更大的个数
        for (int i = r; i <= m; i += i & -i) tree[i]++;
    }
    return inv;
}

int main() {
    vector<long long> a = {2, 4, 1, 3, 5};
    printf("%lld %lld\n", count_inversions(a), count_inversions_bit(a));   // 3 3
    return 0;
}
