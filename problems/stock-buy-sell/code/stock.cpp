// 第 70 题：LeetCode 121 / 122（以及带手续费的 714、最大回撤），C++17。
// 用法（stdin）：第一行 n fee，第二行 n 个价格；输出四个结果。
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <limits>
#include <vector>

// I：最多一次。记住到目前为止的最低价，每天算今天卖出的利润
double one_transaction(const std::vector<double>& p) {
    double lo = std::numeric_limits<double>::infinity(), best = 0;
    for (double x : p) {
        lo = std::min(lo, x);
        best = std::max(best, x - lo);
    }
    return best;
}

// II：任意多次。所有上涨日的涨幅之和
double unlimited(const std::vector<double>& p) {
    double s = 0;
    for (size_t t = 1; t < p.size(); ++t) s += std::max(0.0, p[t] - p[t - 1]);
    return s;
}

// 带手续费：cash = 今天空仓时的最多现金，hold = 今天持仓时的最多现金
double with_fee(const std::vector<double>& p, double fee) {
    double cash = 0, hold = -std::numeric_limits<double>::infinity();
    for (double x : p) {
        const double c2 = std::max(cash, hold + x);       // 今天空仓：昨天就空仓，或者今天卖掉
        const double h2 = std::max(hold, cash - x - fee); // 今天持仓：昨天就持仓，或者今天买入（付手续费）
        cash = c2;
        hold = h2;
    }
    return cash;
}

// 最大回撤：记住之前的最高点，每天算从最高点跌了多少
double max_drawdown(const std::vector<double>& v) {
    double peak = -std::numeric_limits<double>::infinity(), best = 0;
    for (double x : v) {
        peak = std::max(peak, x);
        best = std::max(best, peak - x);
    }
    return best;
}

int main() {
    size_t n;
    double fee;
    if (!(std::cin >> n >> fee)) return 1;
    std::vector<double> p(n);
    for (double& x : p) std::cin >> x;
    std::printf("one %.6f unlimited %.6f with_fee %.6f max_drawdown %.6f\n", one_transaction(p), unlimited(p), with_fee(p, fee),
                max_drawdown(p));
    return 0;
}
