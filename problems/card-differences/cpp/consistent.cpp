// 给定若干次“两张牌的差的绝对值”，数出有多少种和它们一致的数值分配（只看涉及到的牌）。
// 输入：第一行 kind（0 = 基础版 1..10 加三个 0，1 = 改进版 1..13）和 m；之后 m 行 i j d。
// 输出：一致的分配个数。用来核对 code/cards.py 的 consistent()。
#include <cstdio>
#include <cstdlib>
#include <vector>

int kind, m, I[200], J[200], Dv[200];
int cnt[14], val[13], order[13], nord = 0;
bool involved[13];
long long total = 0;

void rec(int k) {
    if (k == nord) { total++; return; }
    int c = order[k];
    for (int v = 0; v <= 13; ++v) {
        if (cnt[v] <= 0) continue;
        bool ok = true;
        for (int e = 0; e < m && ok; ++e) {                       // 和已经赋值的邻居比较
            int o = I[e] == c ? J[e] : (J[e] == c ? I[e] : -1);
            if (o < 0 || val[o] < 0) continue;
            if (std::abs(v - val[o]) != Dv[e]) ok = false;
        }
        if (!ok) continue;
        cnt[v]--; val[c] = v;
        rec(k + 1);
        cnt[v]++; val[c] = -1;
    }
}

int main() {
    if (std::scanf("%d %d", &kind, &m) != 2) return 1;
    for (int e = 0; e < m; ++e) {
        if (std::scanf("%d %d %d", &I[e], &J[e], &Dv[e]) != 3) return 1;
        involved[I[e]] = involved[J[e]] = true;
    }
    if (kind == 0) { cnt[0] = 3; for (int v = 1; v <= 10; ++v) cnt[v] = 1; }
    else for (int v = 1; v <= 13; ++v) cnt[v] = 1;
    for (int c = 0; c < 13; ++c) { val[c] = -1; if (involved[c]) order[nord++] = c; }
    rec(0);
    std::printf("%lld\n", total);
    return 0;
}
