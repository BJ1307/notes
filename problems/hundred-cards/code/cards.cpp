// 一百张卡片：找最小的 c 使 Σ_v ⌊c/v⌋ ≥ N，并给出写法（写 v 的卡 ⌊c/v⌋ 张，多的从 1 里拿掉）。
// 用法：cards N    输出：c / 每个数的张数 / 对方最好的期望
#include <cstdio>
#include <cstdlib>
#include <vector>

long D(long c) { long s = 0; for (long v = 1; v <= c; ++v) s += c / v; return s; }

int main(int argc, char** argv) {
    long N = argc > 1 ? std::atol(argv[1]) : 100;
    long c = 1;
    while (D(c) < N) ++c;                               // 每个数的 v·n_v 都不超过 c 时最多 D(c) 张
    std::vector<long> n(c + 1);
    long tot = 0;
    for (long v = 1; v <= c; ++v) { n[v] = c / v; tot += n[v]; }
    n[1] -= tot - N;                                     // 多出来的从写 1 的卡里拿掉
    std::printf("c %ld\ncards", c);
    double best = 0;
    for (long v = 1; v <= c; ++v) {
        std::printf(" %ld:%ld", v, n[v]);
        if ((double)v * n[v] / N > best) best = (double)v * n[v] / N;
    }
    std::printf("\nev %.6f\n", best);
}
