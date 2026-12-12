// 老鼠和奶酪：对每个 N，枚举你的 m 和对手的 m′（1 到 N − 1 均匀），数你能赢几个。
// 用法：mice N   输出：best 最优的 m 们 / count 赢的个数 总数 / smart 对手选了就必赢的最小 m′
#include <cstdio>
#include <cstdlib>
#include <vector>

int ceilDiv(int a, int b) { return (a + b - 1) / b; }

bool win(int N, int m, int mp) {
    if (m <= 0 || m >= N) return false;                 // 没老鼠或没奶酪
    int A = ceilDiv(N - m, mp);                         // 对手吃完你要几轮
    int B = ceilDiv(N - mp, m);                         // 你吃完对手要几轮
    return B < A;                                       // 对手每轮先动，同一轮吃完算你输
}

int main(int argc, char** argv) {
    int N = argc > 1 ? std::atoi(argv[1]) : 100;
    std::vector<int> cnt(N + 1, 0);
    int top = 0;
    for (int m = 1; m < N; ++m) {
        for (int mp = 1; mp < N; ++mp) cnt[m] += win(N, m, mp);
        if (cnt[m] > top) top = cnt[m];
    }
    std::printf("best");
    for (int m = 1; m < N; ++m) if (cnt[m] == top) std::printf(" %d", m);
    std::printf("\ncount %d %d\n", top, N - 1);
    for (int mp = 1; mp < N; ++mp) {                    // 对手选 m′ 时你无论怎么分都输
        bool any = false;
        for (int m = 1; m < N && !any; ++m) any = win(N, m, mp);
        if (!any) { std::printf("smart %d\n", mp); break; }
    }
}
