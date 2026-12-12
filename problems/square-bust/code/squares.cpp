// 掷到平方数出局的最优停止：主问题（掷出 1 或 4 出局）和追问（累计变成平方数出局）的动态规划。
// 输出：main V0 / main_stop 第一个停的累计 / square V0 / blocks 停的段……
#include <cstdio>
#include <cmath>
#include <vector>

bool isSq(int n) { if (n <= 0) return false; int r = (int)std::lround(std::sqrt((double)n)); return r * r == n; }

int main() {
    const int CAP = 3000;
    std::vector<double> V(CAP + 7), W(CAP + 7);
    std::vector<int> stopW(CAP + 7, 0);
    // 主问题：从大往小算，累计超过 CAP 就停
    for (int s = CAP + 6; s >= 0; --s) {
        if (s > CAP) { V[s] = s; continue; }
        double roll = (V[s + 2] + V[s + 3] + V[s + 5] + V[s + 6]) / 6;   // 掷到 1、4 得 0
        V[s] = roll > s + 1e-12 ? roll : s;
    }
    int firstStop = 0;
    while (V[firstStop] > firstStop + 1e-12) ++firstStop;              // 第一个“停不比掷差”的累计
    std::printf("main %.12f\nmain_stop %d\n", V[0], firstStop);
    // 追问：累计变成平方数就出局
    for (int s = CAP + 6; s >= 0; --s) {
        if (s > CAP) { W[s] = s; stopW[s] = 1; continue; }
        double roll = 0;
        for (int r = 1; r <= 6; ++r) roll += isSq(s + r) ? 0 : W[s + r];
        roll /= 6;
        if (roll > s + 1e-12) W[s] = roll; else { W[s] = s; stopW[s] = 1; }
    }
    std::printf("square %.12f\nblocks", W[0]);
    for (int s = 0; s <= 130; ++s)
        if (stopW[s] && (s == 0 || !stopW[s - 1])) {
            int e = s;
            while (e + 1 <= 130 && stopW[e + 1]) ++e;
            std::printf(" %d-%d", s, e);
        }
    std::printf("\n");
}
