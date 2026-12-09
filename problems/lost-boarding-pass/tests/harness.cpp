// 测试用：读入若干个 n，输出 exact_probs(n) 的每一项，以及一次模拟的结果。
#define main demo_main
#include "../code/seating.cpp"
#undef main

int main() {
    int n, trials;
    mt19937_64 rng(7);
    while (scanf("%d %d", &n, &trials) == 2) {
        vector<double> p = exact_probs(n);
        for (int k = 1; k <= n; ++k) printf("%.17g ", p[k]);
        printf("%.17g\n", simulate(n, trials, rng));
    }
    return 0;
}
