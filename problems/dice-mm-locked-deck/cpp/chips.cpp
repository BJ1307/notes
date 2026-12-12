// 两堆筹码 + 特殊筹码的动态规划（对数效用或风险中性）。
// 用法：./chips [log|linear] [轮数] [xmax]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    bool lin = argc > 1 && std::strcmp(argv[1], "linear") == 0;
    int R = argc > 2 ? std::atoi(argv[2]) : 5;
    int X = argc > 3 ? std::atoi(argv[3]) : 400;
    const int LOCK = 40;
    const double P[3] = {0.5, 0.45, 0.6};               // 公平、事实、信息
    auto u = [&](double w) { return lin ? w : (w > 0 ? std::log(w) : -1e9); };

    std::vector<double> W(X + 1), C(X + 1);              // W：已经加倍；C：特殊筹码还在
    for (int x = 0; x <= X; ++x) { W[x] = u(x); C[x] = u(std::max(x + LOCK, 2 * x)); }
    for (int t = 1; t <= R; ++t) {
        std::vector<double> nW(X + 1), nC(X + 1);
        int act = 0, mk = -1, st = 0;                     // 记下 x = 40 时的动作
        for (int x = 0; x <= X; ++x) {
            double bw = -1e18, bc = -1e18; int bm = -1, bs = 0;
            for (int m = 0; m < 3; ++m)
                for (int s = 0; s <= x; ++s) {
                    int up = std::min(x + s, X), dn = x - s;
                    bw = std::max(bw, P[m] * W[up] + (1 - P[m]) * W[dn]);
                    double v = P[m] * C[up] + (1 - P[m]) * C[dn];
                    if (v > bc + 1e-12) { bc = v; bm = m; bs = s; }
                }
            nW[x] = bw;
            nC[x] = bc;
            if (x == LOCK) { act = 0; mk = bm; st = bs; }
            (void)bm; (void)bs;
        }
        for (int x = 0; x <= X; ++x) {
            double unlock = u(x + LOCK), dbl = nW[std::min(2 * x, X)];
            if (unlock > nC[x] + 1e-12) { nC[x] = unlock; if (x == LOCK) act = 1; }
            if (dbl > nC[x] + 1e-12) { nC[x] = dbl; if (x == LOCK) act = 2; }
        }
        W = nW; C = nC;
        double ce = lin ? C[LOCK] : std::exp(C[LOCK]);
        std::printf("t %d ce %.6f action %d market %d stake %d\n", t, ce, act, mk, st);
    }
    return 0;
}
