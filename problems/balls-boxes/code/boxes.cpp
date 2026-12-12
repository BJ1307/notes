// 两个盒子随机放球、取球：动态规划求最优期望，和“先放一半再取一半”的精确值对比；
// 另外精确计算二维随机游走 n 步后到原点距离的期望。
// 用法：boxes T n    输出：dp 值 / blind 值 / walk2d 值
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    int T = argc > 1 ? std::atoi(argv[1]) : 100;
    int n = argc > 2 ? std::atoi(argv[2]) : 60;
    // V[t][x][y]：还剩 t 回合、两个盒子各 x、y 个球时的最优期望（球数不会超过已经过的回合数）
    int M = T + 1;
    std::vector<double> cur(M * M, 0.0), nxt(M * M, 0.0);   // cur = V[t-1]，按 t 从小到大算
    auto at = [&](std::vector<double>& v, int x, int y) -> double& { return v[x * M + y]; };
    for (int t = 1; t <= T; ++t) {
        for (int x = 0; x + 1 < M; ++x)
            for (int y = 0; x + y + t <= T && y + 1 < M; ++y) {  // 只需要 x + y ≤ T − t 的状态
                double add = 0.5 * at(cur, x + 1, y) + 0.5 * at(cur, x, y + 1);
                double rem = 0.5 * (x > 0 ? 1 + at(cur, x - 1, y) : at(cur, x, y))
                           + 0.5 * (y > 0 ? 1 + at(cur, x, y - 1) : at(cur, x, y));
                at(nxt, x, y) = std::max(add, rem);
            }
        std::swap(cur, nxt);
    }
    std::printf("dp %.10f\n", at(cur, 0, 0));
    // 先放 a = T/2 次再取 r = T/2 次：成功数 = min(X, Y) + min(a − X, r − Y)
    int a = T / 2, r = T - a;
    std::vector<double> pa(a + 1), pr(r + 1);
    for (int k = 0; k <= a; ++k) pa[k] = std::exp(std::lgamma(a + 1.0) - std::lgamma(k + 1.0) - std::lgamma(a - k + 1.0) - a * std::log(2.0));
    for (int k = 0; k <= r; ++k) pr[k] = std::exp(std::lgamma(r + 1.0) - std::lgamma(k + 1.0) - std::lgamma(r - k + 1.0) - r * std::log(2.0));
    double bl = 0;
    for (int x = 0; x <= a; ++x)
        for (int y = 0; y <= r; ++y) bl += pa[x] * pr[y] * (std::min(x, y) + std::min(a - x, r - y));
    std::printf("blind %.10f\n", bl);
    // 二维随机游走：位置分布一步步推，最后算 E[sqrt(x² + y²)]
    int S = 2 * n + 1;
    std::vector<double> P(S * S, 0.0), Q(S * S, 0.0);
    P[n * S + n] = 1.0;
    for (int step = 0; step < n; ++step) {
        std::fill(Q.begin(), Q.end(), 0.0);
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j) {
                double p = P[i * S + j];
                if (p == 0) continue;
                if (i + 1 < S) Q[(i + 1) * S + j] += p / 4;
                if (i > 0) Q[(i - 1) * S + j] += p / 4;
                if (j + 1 < S) Q[i * S + j + 1] += p / 4;
                if (j > 0) Q[i * S + j - 1] += p / 4;
            }
        std::swap(P, Q);
    }
    double e = 0;
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j) e += P[i * S + j] * std::sqrt(double((i - n) * (i - n) + (j - n) * (j - n)));
    std::printf("walk2d %.10f\n", e);
}
