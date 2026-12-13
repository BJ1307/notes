// 六个球：枚举 6! 种排列，数严格递增、严格递减、以及“交换一对位置就递增”的排列个数。
#include <algorithm>
#include <cstdio>

static bool inc(const int* p, int n) { for (int i = 0; i + 1 < n; ++i) if (p[i] >= p[i + 1]) return false; return true; }
static bool dec(const int* p, int n) { for (int i = 0; i + 1 < n; ++i) if (p[i] <= p[i + 1]) return false; return true; }

int main(int, char**) {
    const int n = 6;
    int p[n] = {0, 1, 2, 3, 4, 5};
    int total = 0, mono = 0, swapAny = 0, swapAdj = 0;
    do {
        ++total;
        bool m = inc(p, n) || dec(p, n);
        mono += m;
        bool any = inc(p, n), adj = inc(p, n);
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) {
                int q[n];
                std::copy(p, p + n, q);
                std::swap(q[i], q[j]);
                if (inc(q, n)) { any = true; if (j == i + 1) adj = true; }
            }
        swapAny += (any || dec(p, n));
        swapAdj += (adj || dec(p, n));
    } while (std::next_permutation(p, p + n));
    std::printf("total %d mono %d swap_any %d swap_adjacent %d\n", total, mono, swapAny, swapAdj);
}
