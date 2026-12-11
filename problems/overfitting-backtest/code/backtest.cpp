// 第 98 题：最小的回测引擎（C++17，只用标准库）。
// 输入：n cost ppy，然后 n 个仓位 pos[t]（t 期持有，只能用 t−1 之前的信息决定），然后 n 个收益 ret[t]。
// 输出：每期平均盈亏、年化夏普、平均换手、最大回撤、胜率。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

int main() {
    size_t n;
    double cost, ppy;
    std::cin >> n >> cost >> ppy;
    std::vector<double> pos(n), ret(n);
    for (auto& v : pos) std::cin >> v;
    for (auto& v : ret) std::cin >> v;
    double prev = 0, sum = 0, sum2 = 0, turn = 0, eq = 0, peak = 0, maxdd = 0;
    size_t active = 0, wins = 0;
    for (size_t t = 0; t < n; ++t) {
        const double tr = std::fabs(pos[t] - prev);        // 这一期调仓的数量
        const double pnl = pos[t] * ret[t] - cost * tr;     // 持仓盈亏减去交易成本
        prev = pos[t];
        sum += pnl; sum2 += pnl * pnl; turn += tr;
        eq += pnl;
        peak = std::max(peak, eq);
        maxdd = std::max(maxdd, peak - eq);                 // 从最高点回落的最大幅度
        if (pos[t] != 0) { ++active; wins += pnl > 0; }
    }
    const double mean = sum / n;
    const double sd = std::sqrt(sum2 / n - mean * mean);    // 和 numpy 的 std（ddof = 0）一致
    std::printf("mean %.8f sharpe %.6f turnover %.6f maxdd %.6f hit %.6f\n", mean, mean / sd * std::sqrt(ppy),
                turn / n, maxdd, active ? static_cast<double>(wins) / active : 0.0);
    return 0;
}
