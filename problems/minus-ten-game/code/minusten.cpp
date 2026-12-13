// 1 到 100 选数、大的减 10 再比：检查“k 和 k+10 各一半”对所有对手纯策略的最坏结果。
// 用法：minusten    输出：最坏结果为 0（保证不输）的 k 的范围，以及 81..100 均匀出时的最坏结果
#include <cstdio>

int payoff(int a, int b) {              // +1 a 赢，−1 a 输，0 平局（正好大 10 算平局）
    if (a == b) return 0;
    if (a < b) return -payoff(b, a);
    int x = a - 10;
    return x > b ? 1 : (x < b ? -1 : 0);
}

int main(int argc, char**) {
    if (argc > 1) return 1;
    int lo = -1, hi = -1;
    for (int k = 1; k + 10 <= 100; ++k) {
        int worst2 = 4;                       // 用“两倍期望”避免小数：payoff(k,b) + payoff(k+10,b)
        for (int b = 1; b <= 100; ++b) {
            int v = payoff(k, b) + payoff(k + 10, b);
            if (v < worst2) worst2 = v;
        }
        if (worst2 == 0) { if (lo < 0) lo = k; hi = k; }
    }
    int worstU = 100;                         // 81..100 均匀：20 倍期望
    for (int b = 1; b <= 100; ++b) {
        int v = 0;
        for (int a = 81; a <= 100; ++a) v += payoff(a, b);
        if (v < worstU) worstU = v;
    }
    std::printf("pair_ok %d %d uniform_worst_x20 %d\n", lo, hi, worstU);
}
