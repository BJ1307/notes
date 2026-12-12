// 投球比赛的动态规划（后手）：输出对手一（一直投 10）和对手二（先投 100、中了改投 10）的获胜概率。
// 用法：./bball N tie
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

const int S[6] = {10, 20, 30, 40, 50, 100};
const double P[6] = {1.0, 0.45, 0.28, 0.20, 0.15, 0.06};

double solve(int N, double tie, bool hundred) {
    int off = 10 * N + 10, size = 2 * off + 1;
    auto idx = [&](int i) { return std::min(std::max(i, 0), size - 1); };
    std::vector<std::vector<double>> V(2, std::vector<double>(size)), W = V;
    for (int f = 0; f < 2; ++f)
        for (int i = 0; i < size; ++i) { int L = i - off; V[f][i] = L > 0 ? 1.0 : (L == 0 ? tie : 0.0); }
    for (int r = N - 1; r >= 0; --r) {
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < size; ++i) {
                int L = i - off;
                // 对手这一投：一直投 10；或者还没中过 100 时投 100
                int no = 1; int o[2] = {10, 0}; double po[2] = {1.0, 0.0}; int f2[2] = {f, f};
                if (hundred && !f) { no = 2; o[0] = 100; po[0] = 0.06; f2[0] = 1; o[1] = 0; po[1] = 0.94; f2[1] = 0; }
                double tot = 0;
                for (int k = 0; k < no; ++k) {
                    int base = L - o[k] / 10; double best = 0;
                    for (int t = 0; t < 6; ++t) {
                        double v = P[t] * V[f2[k]][idx(base + S[t] / 10 + off)] + (1 - P[t]) * V[f2[k]][idx(base + off)];
                        best = std::max(best, v);
                    }
                    tot += po[k] * best;
                }
                W[f][i] = tot;
            }
        std::swap(V, W);
    }
    return V[0][off];
}

int main(int argc, char** argv) {
    int N = argc > 1 ? std::atoi(argv[1]) : 10;
    double tie = argc > 2 ? std::atof(argv[2]) : 0.0;
    std::printf("ten %.10f\nhundred %.10f\n", solve(N, tie, false), solve(N, tie, true));
    return 0;
}
