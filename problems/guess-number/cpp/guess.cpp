// 猜 1..n 的秘密数（每猜一次 1 美元，猜错告诉大小）：最优二叉搜索树的区间动态规划。
// cost[i][j] = W(i..j) + min_r (cost[i][r-1] + cost[r+1][j])，W 是 i..j 的概率和。
// 用法：./guess  输出均匀分布和 P(1)=0.4 两种情形的期望花费、所有最优的第一次猜法、以及 P(1) 的临界值。
#include <cstdio>
#include <vector>

struct Result { double cost; std::vector<int> firsts; };

Result solve(const std::vector<double>& p) {
    int n = (int)p.size();
    // c[i][j]，1 ≤ i ≤ j ≤ n；i > j 时为 0。多开一圈省去边界判断。
    std::vector<std::vector<double>> c(n + 2, std::vector<double>(n + 2, 0.0));
    std::vector<double> pre(n + 1, 0.0);
    for (int k = 1; k <= n; ++k) pre[k] = pre[k - 1] + p[k - 1];
    for (int len = 1; len <= n; ++len)
        for (int i = 1; i + len - 1 <= n; ++i) {
            int j = i + len - 1;
            double best = 1e18;
            for (int r = i; r <= j; ++r) {
                double v = c[i][r - 1] + c[r + 1][j];
                if (v < best) best = v;
            }
            c[i][j] = pre[j] - pre[i - 1] + best;
        }
    Result res{c[1][n], {}};
    for (int r = 1; r <= n; ++r)  // 第一次猜 r 的花费和最优值相差不到 1e-12 的都算最优
        if (pre[n] + c[1][r - 1] + c[r + 1][n] < res.cost + 1e-12) res.firsts.push_back(r);
    return res;
}

int main() {
    const int n = 11;
    std::vector<double> uni(n, 1.0 / n), sk(n, 0.06);
    sk[0] = 0.40;
    for (auto* pr : {&uni, &sk}) {
        Result r = solve(*pr);
        std::printf("%.10f", r.cost);
        for (int f : r.firsts) std::printf(" %d", f);
        std::printf("\n");
    }
    // 二分找临界值：P(1) = q、其余均分，q 超过多少时“先猜 1”成为最优
    double lo = 0, hi = 1;
    for (int it = 0; it < 60; ++it) {
        double q = (lo + hi) / 2;
        std::vector<double> p(n, (1 - q) / (n - 1));
        p[0] = q;
        Result r = solve(p);
        (r.firsts[0] == 1 ? hi : lo) = q;
    }
    std::printf("%.10f\n", hi);
    return 0;
}
