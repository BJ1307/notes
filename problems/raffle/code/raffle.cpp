// 抽奖游戏：从最后一轮往前倒推。状态是你上一轮买了几张（≥ 25 都算 25，因为 A 已经是 0）。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

struct Prize { int kind; double value; };                  // kind: 0 现金券 1 电子产品 2 美食 3 旅行
const double RATE[4] = {0.10, 0.20, 0.05, 0.15};             // C 买价值的比例
const int D_KIND = 1, A_BASE = 25, B_MAX = 20, NMAX = 400;

int fixed_others(const Prize& p, int prev) {                 // A + C + D（B 单独平均）
    int a = std::max(0, A_BASE - prev);
    int c = (int)std::floor(RATE[p.kind] * p.value + 0.5);   // 四舍五入，0.5 进位
    int d = p.kind == D_KIND ? 20 : 0;
    return a + c + d;
}

double ev(int n, double value, int fixed) {                  // E[n V / (n + fixed + B)] − n，B 在 0..20 均匀
    double s = 0;
    for (int b = 0; b <= B_MAX; ++b) {
        int tot = n + fixed + b;
        if (tot > 0) s += (double)n / tot;
    }
    return value * s / (B_MAX + 1) - n;
}

int main() {
    std::vector<Prize> P = {{2, 40}, {0, 100}, {1, 150}, {3, 200}, {2, 60},
                            {0, 80}, {3, 300}, {1, 250}, {2, 50}, {0, 30}};
    const int T = P.size(), FIRST = 5;
    std::vector<std::vector<double>> V(T + 1, std::vector<double>(A_BASE + 1, 0.0));
    std::vector<std::vector<int>> N(T, std::vector<int>(A_BASE + 1, 0));
    for (int t = T - 1; t >= FIRST; --t)                     // 倒推
        for (int s = 0; s <= A_BASE; ++s) {
            int fixed = fixed_others(P[t], s);
            double best = -1e18; int arg = 0;
            for (int n = 0; n <= NMAX; ++n) {
                double v = ev(n, P[t].value, fixed) + V[t + 1][std::min(n, A_BASE)];
                if (v > best) { best = v; arg = n; }
            }
            V[t][s] = best; N[t][s] = arg;
        }
    std::printf("最优期望利润 %.4f\n票数", V[FIRST][0]);
    for (int t = FIRST, prev = 0; t < T; ++t) {              // 沿着最优路径走一遍
        int n = N[t][std::min(prev, A_BASE)];
        std::printf(" %d", n);
        prev = n;
    }
    std::printf("\n");
}
