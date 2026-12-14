// 第 331 题：三只青蛙、“三只纪录之和”目标下的最优策略，用动态规划精确算。
// 每只青蛙的状态 = (当前连跑 s, 纪录 m)，s ≤ m ≤ M（M 是截断上限，连跑超过 M 的概率可以忽略）。
// V_n(三只的状态) = 还剩 n 跳时，未来纪录增量之和的最大期望。
// 用法：cs_frogs 跳数 截断上限
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    int N = argc > 1 ? std::atoi(argv[1]) : 100;
    int M = argc > 2 ? std::atoi(argv[2]) : 15;
    const double p = 0.5;
    std::vector<std::vector<int>> id(M + 1, std::vector<int>(M + 1, -1));
    std::vector<int> S, Mx;                                   // 编号 → (s, m)
    for (int m = 0; m <= M; ++m)
        for (int s = 0; s <= m; ++s) { id[s][m] = (int)S.size(); S.push_back(s); Mx.push_back(m); }
    int P = (int)S.size();                                    // 一只青蛙的状态数
    std::vector<int> SU(P), RW(P), FA(P);                     // 成功后的状态、成功带来的纪录增量、失败后的状态
    for (int k = 0; k < P; ++k) {
        int ns = std::min(S[k] + 1, M), nm = std::max(Mx[k], ns);
        SU[k] = id[ns][nm]; RW[k] = nm - Mx[k]; FA[k] = id[0][Mx[k]];
    }
    long T = (long)P * P * P;
    std::vector<float> V(T, 0.f), W(T, 0.f);                  // V：还剩 n − 1 跳；W：还剩 n 跳
    auto at = [P](int a, int b, int c) { return ((long)a * P + b) * P + c; };
    for (int n = 1; n <= N; ++n) {
        for (int a = 0; a < P; ++a)
            for (int b = 0; b < P; ++b)
                for (int c = 0; c < P; ++c) {
                    double v1 = p * (RW[a] + V[at(SU[a], b, c)]) + (1 - p) * V[at(FA[a], b, c)];   // 跳第 1 只
                    double v2 = p * (RW[b] + V[at(a, SU[b], c)]) + (1 - p) * V[at(a, FA[b], c)];   // 跳第 2 只
                    double v3 = p * (RW[c] + V[at(a, b, SU[c])]) + (1 - p) * V[at(a, b, FA[c])];   // 跳第 3 只
                    W[at(a, b, c)] = (float)std::max(v1, std::max(v2, v3));
                }
        std::swap(V, W);
    }
    std::printf("三只青蛙、%d 跳、纪录之和的最优期望 = %.4f（截断 M = %d）\n", N, V[at(0, 0, 0)], M);
}
