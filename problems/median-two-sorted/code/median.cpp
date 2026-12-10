// 第 42 题：两个有序数组合并后的中位数（二分切口），以及两个对照方法。
// 输入第一行是模式：
//   trace           之后一行 m 和 m 个数，一行 n 和 n 个数：打印二分的每一步和答案
//   test T seed     随机生成 T 组数据，三种方法都和"合并后取中间"对拍
//   steps m n       两个长度为 m、n 的数组，数二分一共走了几步
#include <algorithm>  // std::merge, std::max, std::min, std::upper_bound, std::swap
#include <cstdio>     // std::printf
#include <iostream>   // std::cin
#include <limits>     // std::numeric_limits：充当 −∞ 和 +∞
#include <random>     // std::mt19937_64：随机测试
#include <stdexcept>  // std::invalid_argument
#include <string>
#include <vector>

using ll = long long;
const ll NEG = std::numeric_limits<ll>::min();   // "切口左边没有元素"时用的 −∞
const ll POS = std::numeric_limits<ll>::max();   // "切口右边没有元素"时用的 +∞

// 二分切口。a、b 按值传入（拷贝一份），这样可以放心地交换；verbose 为真时打印每一步。
// steps 不为空时，把循环次数写进去。
double median_partition(std::vector<ll> a, std::vector<ll> b, bool verbose = false, int* steps = nullptr) {
    if (a.size() > b.size()) std::swap(a, b);           // 让 a 是较短的那个，保证 j ∈ [0, n]
    const int m = static_cast<int>(a.size()), n = static_cast<int>(b.size());
    if (m + n == 0) throw std::invalid_argument("both arrays are empty");
    const int half = (m + n + 1) / 2;                    // 左半边的元素个数
    int lo = 0, hi = m, count = 0;                       // i 的范围 [0, m]
    while (lo <= hi) {
        ++count;
        const int i = lo + (hi - lo) / 2;                // 中点；写成 lo + (hi−lo)/2 防止 lo+hi 溢出
        const int j = half - i;                          // b 里取前 j 个
        const ll al = i > 0 ? a[i - 1] : NEG;            // a 切口左边最后一个
        const ll ar = i < m ? a[i] : POS;                // a 切口右边第一个
        const ll bl = j > 0 ? b[j - 1] : NEG;
        const ll br = j < n ? b[j] : POS;
        if (verbose)
            std::printf("step %d lo=%d hi=%d i=%d j=%d a_left=%s a_right=%s b_left=%s b_right=%s\n", count, lo, hi, i, j,
                        al == NEG ? "-inf" : std::to_string(al).c_str(), ar == POS ? "+inf" : std::to_string(ar).c_str(),
                        bl == NEG ? "-inf" : std::to_string(bl).c_str(), br == POS ? "+inf" : std::to_string(br).c_str());
        if (al > br) {                                   // a 取多了，切口往左
            hi = i - 1;
        } else if (bl > ar) {                            // a 取少了，切口往右
            lo = i + 1;
        } else {                                         // 左边每个数 ≤ 右边每个数
            if (steps) *steps = count;
            const ll left_max = std::max(al, bl);
            if ((m + n) % 2 == 1) return static_cast<double>(left_max);
            const ll right_min = std::min(ar, br);
            // 先转成 double 再相加：两个很大的 long long 直接相加会溢出
            return (static_cast<double>(left_max) + static_cast<double>(right_min)) / 2.0;
        }
    }
    throw std::invalid_argument("input not sorted");      // 排好序的输入不会走到这里
}

// 第 k 小（k 从 1 开始）：每次比较两边第 k/2 个，扔掉较小那边的前一段。
ll kth(const std::vector<ll>& a, const std::vector<ll>& b, ll k) {
    std::size_t ia = 0, ib = 0;                          // 两边已经扔掉的个数
    while (true) {
        if (ia == a.size()) return b[ib + k - 1];
        if (ib == b.size()) return a[ia + k - 1];
        if (k == 1) return std::min(a[ia], b[ib]);
        const std::size_t step = static_cast<std::size_t>(k / 2);
        const std::size_t na = std::min(ia + step, a.size()) - 1;   // 这边看的位置
        const std::size_t nb = std::min(ib + step, b.size()) - 1;
        if (a[na] <= b[nb]) { k -= static_cast<ll>(na - ia + 1); ia = na + 1; }
        else                { k -= static_cast<ll>(nb - ib + 1); ib = nb + 1; }
    }
}

double median_kth(const std::vector<ll>& a, const std::vector<ll>& b) {
    const ll n = static_cast<ll>(a.size() + b.size());
    if (n % 2) return static_cast<double>(kth(a, b, n / 2 + 1));
    return (static_cast<double>(kth(a, b, n / 2)) + static_cast<double>(kth(a, b, n / 2 + 1))) / 2.0;
}

// 在数值上二分：最小的 v，使得两个数组里 ≤ v 的元素个数 ≥ k
ll kth_by_value(const std::vector<ll>& a, const std::vector<ll>& b, ll k) {
    ll lo = std::min(a.empty() ? b.front() : a.front(), b.empty() ? a.front() : b.front());
    ll hi = std::max(a.empty() ? b.back() : a.back(), b.empty() ? a.back() : b.back());
    while (lo < hi) {
        const ll mid = lo + (hi - lo) / 2;              // 负数时 C++ 的 / 向零取整，这里 hi−lo ≥ 0，没问题
        // upper_bound 返回第一个 > mid 的位置，减去 begin 就是 ≤ mid 的个数
        const ll cnt = (std::upper_bound(a.begin(), a.end(), mid) - a.begin()) +
                       (std::upper_bound(b.begin(), b.end(), mid) - b.begin());
        if (cnt >= k) hi = mid; else lo = mid + 1;
    }
    return lo;
}

double median_by_value(const std::vector<ll>& a, const std::vector<ll>& b) {
    const ll n = static_cast<ll>(a.size() + b.size());
    if (n % 2) return static_cast<double>(kth_by_value(a, b, n / 2 + 1));
    return (static_cast<double>(kth_by_value(a, b, n / 2)) + static_cast<double>(kth_by_value(a, b, n / 2 + 1))) / 2.0;
}

// 对照：std::merge 合并两个有序区间（线性时间），再取中间
double brute(const std::vector<ll>& a, const std::vector<ll>& b) {
    std::vector<ll> c(a.size() + b.size());
    std::merge(a.begin(), a.end(), b.begin(), b.end(), c.begin());
    const std::size_t n = c.size();
    if (n % 2) return static_cast<double>(c[n / 2]);
    return (static_cast<double>(c[n / 2 - 1]) + static_cast<double>(c[n / 2])) / 2.0;
}

std::vector<ll> read_array() {
    int len; std::cin >> len;
    std::vector<ll> v(len);
    for (auto& x : v) std::cin >> x;
    return v;
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "trace") {
        auto a = read_array(), b = read_array();
        double med = median_partition(a, b, true);
        std::printf("median %.1f\n", med);
        std::printf("check kth=%.1f by_value=%.1f brute=%.1f\n", median_kth(a, b), median_by_value(a, b), brute(a, b));
    } else if (mode == "test") {
        int T; unsigned long long seed; std::cin >> T >> seed;
        std::mt19937_64 rng(seed);                                     // 64 位梅森旋转随机数
        int bad = 0;
        for (int t = 0; t < T; ++t) {
            int m = static_cast<int>(rng() % 9), n = static_cast<int>(rng() % 9);
            if (m + n == 0) continue;
            std::vector<ll> a(m), b(n);
            for (auto& x : a) x = static_cast<ll>(rng() % 11) - 5;    // 小值域，故意制造很多重复
            for (auto& x : b) x = static_cast<ll>(rng() % 11) - 5;
            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            double e = brute(a, b);
            if (median_partition(a, b) != e || median_kth(a, b) != e || median_by_value(a, b) != e) ++bad;
        }
        // 极端值：两个接近 long long 上限的数取平均，不能溢出
        std::vector<ll> big1{POS - 1}, big2{POS - 3};
        std::printf("random %d bad %d\n", T, bad);
        std::printf("huge %.1f\n", median_partition(big1, big2));
    } else if (mode == "steps") {
        int m, n; std::cin >> m >> n;
        std::vector<ll> a(m), b(n);
        for (int i = 0; i < m; ++i) a[i] = static_cast<ll>(n) + i;     // a 的每个数都比 b 的大
        for (int i = 0; i < n; ++i) b[i] = i;                          // 这样切口在 a 的最左端，二分要走满
        int steps = 0;
        double med = median_partition(a, b, false, &steps);
        std::printf("m %d n %d median %.1f steps %d\n", m, n, med, steps);
    }
    return 0;
}
