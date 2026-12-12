// 两颗骰子的加价拍卖：退出价策略的期望收益，以及对“退出价 = 2d”的最优反应区间（网格步长 1/4）。
// 输出：sym u1 u2 / naive u1 u2 / lam3 u1 u2 / br d 最低 最高 收益
#include <cstdio>
#include <cmath>
#include <functional>

typedef std::function<double(int)> Strat;

void payoffs(Strat s1, Strat s2, double& u1, double& u2) {
    u1 = u2 = 0;
    for (int d1 = 1; d1 <= 6; ++d1)
        for (int d2 = 1; d2 <= 6; ++d2) {
            double t1 = s1(d1), t2 = s2(d2), v = d1 + d2;
            if (t1 > t2 + 1e-12) u1 += v - t2;                  // 对手先退出，我付他的退出价
            else if (t2 > t1 + 1e-12) u2 += v - t1;
            else { u1 += 0.5 * (v - t1); u2 += 0.5 * (v - t1); }  // 同时退出：各一半
        }
    u1 /= 36; u2 /= 36;
}

double mine(int d1, double t, Strat s2) {                    // 我骰子 d1、退出价 t 的期望收益
    double u = 0;
    for (int d2 = 1; d2 <= 6; ++d2) {
        double t2 = s2(d2), v = d1 + d2;
        if (t > t2 + 1e-12) u += v - t2;
        else if (std::fabs(t - t2) <= 1e-12) u += 0.5 * (v - t);
    }
    return u / 6;
}

int main() {
    Strat sym = [](int d) { return 2.0 * d; };
    Strat nai = [](int d) { return d + 3.5; };
    Strat a1 = [](int d) { return 3.0 * d; }, a2 = [](int d) { return 1.5 * d; };
    double u1, u2;
    payoffs(sym, sym, u1, u2); std::printf("sym %.9f %.9f\n", u1, u2);
    payoffs(nai, nai, u1, u2); std::printf("naive %.9f %.9f\n", u1, u2);
    payoffs(a1, a2, u1, u2); std::printf("lam3 %.9f %.9f\n", u1, u2);
    for (int d = 1; d <= 6; ++d) {
        double best = -1e9, lo = 0, hi = 0;
        for (int k = 0; k <= 60; ++k) {
            double t = k / 4.0, v = mine(d, t, sym);
            if (v > best + 1e-12) { best = v; lo = hi = t; }
            else if (std::fabs(v - best) <= 1e-12) hi = t;
        }
        std::printf("br %d %.2f %.2f %.9f\n", d, lo, hi, best);
    }
}
