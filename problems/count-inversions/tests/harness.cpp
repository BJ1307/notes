// 测试用：读入 T 组数组，每组输出两种方法的逆序对数。
#define main demo_main
#include "../code/inversions.cpp"
#undef main

int main() {
    int T;
    if (scanf("%d", &T) != 1) return 0;
    while (T--) {
        int n;
        if (scanf("%d", &n) != 1) return 1;
        vector<long long> a(n);
        for (auto& x : a) if (scanf("%lld", &x) != 1) return 1;
        printf("%lld %lld\n", count_inversions(a), count_inversions_bit(a));
    }
    return 0;
}
