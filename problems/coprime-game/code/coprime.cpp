// 2 到 30 的互质取数游戏：用“已用素数”的位掩码做记忆化搜索。
// 用法：coprime    输出：先手是否必胜，以及所有必胜的第一步
#include <cstdio>
#include <cstring>

const int P[10] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
int mask[31];                         // mask[n]：n 的素因子集合
signed char memo[1 << 10];            // -1 未知，0 必输，1 必胜（轮到走的人）

bool win(int used) {
    if (memo[used] >= 0) return memo[used];
    bool w = false;
    for (int n = 2; n <= 30 && !w; ++n)
        if (!(mask[n] & used) && !win(used | mask[n])) w = true;   // 有一步让对方必输
    memo[used] = w;
    return w;
}

int main(int argc, char**) {
    if (argc > 1) return 1;
    for (int n = 2; n <= 30; ++n) {
        mask[n] = 0;
        for (int i = 0; i < 10; ++i) if (n % P[i] == 0) mask[n] |= 1 << i;
    }
    std::memset(memo, -1, sizeof memo);
    std::printf("first_wins %d moves", win(0) ? 1 : 0);
    for (int n = 2; n <= 30; ++n) if (!win(mask[n])) std::printf(" %d", n);
    std::printf("\n");
}
