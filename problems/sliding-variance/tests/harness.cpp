// 测试用：读入 k b c n 和 n 个数，每一步输出四种方法的方差（nan 原样输出）。
#define main demo_main
#include "../code/sliding_var.cpp"
#undef main

int main() {
    long long k, b, c, n;
    while (scanf("%lld %lld %lld %lld", &k, &b, &c, &n) == 4) {
        SlidingVariance ex(k);
        EWVariance ew = EWVariance::for_window(k);
        BlockVariance bl(k, b);
        ExpHistVariance eh(k, c);
        for (long long i = 0; i < n; ++i) {
            double x;
            if (scanf("%lf", &x) != 1) return 1;
            printf("%.17g %.17g %.17g %.17g\n", ex.push(x), ew.push(x), bl.push(x), eh.push(x));
        }
    }
    return 0;
}
