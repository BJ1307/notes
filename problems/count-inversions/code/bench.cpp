// 测速：随机数组上，归并和树状数组两种做法各跑一次，输出 n、两个结果、两个耗时（毫秒）。
#define main demo_main
#include "inversions.cpp"
#undef main
#include <chrono>
#include <random>

int main() {
    mt19937_64 rng(1);
    for (int n : {10000, 100000, 1000000, 10000000}) {
        vector<long long> a(n);
        for (auto& x : a) x = (long long)(rng() >> 1);
        auto t0 = chrono::steady_clock::now();
        long long x = count_inversions(a);
        auto t1 = chrono::steady_clock::now();
        long long y = count_inversions_bit(a);
        auto t2 = chrono::steady_clock::now();
        auto ms = [](auto d) { return chrono::duration<double, milli>(d).count(); };
        printf("%d %lld %lld %.2f %.2f\n", n, x, y, ms(t1 - t0), ms(t2 - t1));
    }
    return 0;
}
