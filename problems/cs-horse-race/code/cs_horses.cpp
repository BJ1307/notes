// 第 333 题：(1) 三匹固定步长的马一起跑，模拟各自严格第一的概率；
//            (2) 你每步自选步长、对手固定，用动态规划算最大胜率。
// 用法：cs_horses 模拟场数
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

const int GOAL = 12;
const double P[4] = {0, 0.75, 0.375, 0.25};             // 步长 k 前进的概率

int main(int argc, char** argv) {
    long T = argc > 1 ? std::atol(argv[1]) : 1000000;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> U(0, 1);
    long first[4] = {0, 0, 0, 0};
    for (long t = 0; t < T; ++t) {
        int pos[4] = {0, 0, 0, 0};
        while (true) {
            for (int k = 1; k <= 3; ++k) if (U(rng) < P[k]) pos[k] += k;   // 每匹马独立地前进或不动
            int done = 0, who = 0;
            for (int k = 1; k <= 3; ++k) if (pos[k] >= GOAL) { ++done; who = k; }
            if (done == 1) { ++first[who]; break; }    // 恰好一匹到：它严格第一
            if (done > 1) break;                        // 同时到：平局，没人得分
        }
    }
    for (int k = 1; k <= 3; ++k) std::printf("步长 %d 严格第一的概率 %.4f\n", k, double(first[k]) / T);

    for (int opp = 1; opp <= 3; ++opp) {
        double V[GOAL + 1][GOAL + 1] = {};                // V[x][y]：你在 x、对手在 y 时的最大胜率
        double q = P[opp];
        for (int x = GOAL - 1; x >= 0; --x)
            for (int y = GOAL - 1; y >= 0; --y) {
                double best = 0;
                for (int k = 1; k <= 3; ++k) {
                    double p = P[k], val = 0;
                    for (int mm = 0; mm <= 1; ++mm)
                        for (int om = 0; om <= 1; ++om) {
                            if (!mm && !om) continue;     // 都不动：状态不变，下面除掉
                            double pr = (mm ? p : 1 - p) * (om ? q : 1 - q);
                            int X = mm ? std::min(GOAL, x + k) : x, Y = om ? std::min(GOAL, y + opp) : y;
                            double v = Y >= GOAL ? 0.0 : (X >= GOAL ? 1.0 : V[X][Y]);
                            val += pr * v;
                        }
                    best = std::max(best, val / (1 - (1 - p) * (1 - q)));
                }
                V[x][y] = best;
            }
        std::printf("对手固定步长 %d：你自选步长的最大胜率 %.4f\n", opp, V[0][0]);
    }
}
