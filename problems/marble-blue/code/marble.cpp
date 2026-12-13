// 99 绿 1 红（+ 蓝）摸球：动态规划求最优期望。
// 用法：marble greens mode    mode = 0 没有蓝球；1 蓝球让奖金翻倍（之后绿球值 2）；2 蓝球只把当前的钱翻倍
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

int G0, MODE;
std::vector<double> memo;          // 下标 (G, b, k, m) 压成一维
std::vector<char> seen;
int KMAX;

int idx(int G, int b, int k, int m) { return ((G * 2 + b) * (KMAX + 1) + k) * 2 + (m - 1); }

double V(int G, int b, int k, int m) {   // 剩余绿球 G、蓝球还在 b、手里 k、每个绿球值 m
    int id = idx(G, b, k, m);
    if (seen[id]) return memo[id];
    int n = G + 1 + b;                    // 红球还在
    double draw = 0;
    if (G) draw += double(G) / n * V(G - 1, b, k + m, m);
    if (b) draw += 1.0 / n * V(G, 0, 2 * k, MODE == 1 ? 2 * m : m);
    seen[id] = 1;
    return memo[id] = std::max(double(k), draw);
}

int main(int argc, char** argv) {
    G0 = argc > 1 ? std::atoi(argv[1]) : 99;
    MODE = argc > 2 ? std::atoi(argv[2]) : 1;
    KMAX = 4 * G0 + 4;
    memo.assign((G0 + 1) * 2 * (KMAX + 1) * 2, 0.0);
    seen.assign(memo.size(), 0);
    std::printf("%.6f\n", V(G0, MODE ? 1 : 0, 0, 1));
}
