// 两个骰子的乘积走 100 格：每个格子 x、你看到的骰子 a 下，最优的 2 wide 报价中心和最大数量 S。
// 输出每行：x a centre S ev（和 code/product.py 的 best_market 同一个网格：中心步长 0.05，S = 1..SMAX）。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

const int GOAL = 100;
double V[GOAL + 40];

double bot(int x, int a, int b) { return 1 + V[x + a * b]; }   // 机器人的估值

double units(int S) { return (1 - std::pow(0.9, S)) / 0.1; }   // 对你有利时平均成交几份

double ev(int x, int a, double c, int S) {
    double tot = 0, bid = c - 1, ask = c + 1;
    for (int b = 1; b <= 6; ++b) {
        double v = bot(x, a, b);
        if (bid <= v && v <= ask) tot += std::min(ask - v, v - bid) * units(S);
        else tot -= (v > ask ? v - ask : bid - v) * S;
    }
    return tot / 6;
}

int main(int argc, char** argv) {
    int SMAX = argc > 1 ? std::atoi(argv[1]) : 20;
    for (int x = GOAL - 1; x >= 0; --x) {                        // 从后往前算期望回合数
        double s = 0;
        for (int a = 1; a <= 6; ++a) for (int b = 1; b <= 6; ++b) s += V[x + a * b];
        V[x] = 1 + s / 36;
    }
    for (int x = 0; x < GOAL; ++x)
        for (int a = 1; a <= 6; ++a) {
            double lo = 1e9, hi = -1e9;
            for (int b = 1; b <= 6; ++b) { lo = std::min(lo, bot(x, a, b)); hi = std::max(hi, bot(x, a, b)); }
            double bc = 0, be = -1e18; int bs = 0;
            int n = int(std::floor((hi - lo + 3.0) / 0.05 + 1e-9));
            for (int i = 0; i <= n; ++i) {
                double c = lo - 1.5 + 0.05 * i;
                for (int S = 1; S <= SMAX; ++S) {
                    double e = ev(x, a, c, S);
                    if (e > be + 1e-12) { be = e; bc = c; bs = S; }
                }
            }
            std::printf("%d %d %.4f %d %.6f\n", x, a, bc, bs, be);
        }
    std::printf("V0 %.6f\n", V[0]);
    return 0;
}
