// 考场版：LeetCode 121（只买卖一次）和 122（任意多次，最多持有一股），C++17
// 输入：第一个数是天数 n，后面 n 个价格。输出两行：第 I 题的答案、第 II 题的答案。
#include <algorithm>
#include <climits>
#include <iostream>
#include <vector>

int maxProfitI(const std::vector<int>& prices) {
    int lo = INT_MAX;                            // 到今天为止的最低价
    int best = 0;                                // 不交易时利润是 0
    for (int x : prices) {
        lo = std::min(lo, x);                    // 先更新最低价
        best = std::max(best, x - lo);           // 再算今天卖出的利润
    }
    return best;
}

int maxProfitII(const std::vector<int>& prices) {
    int total = 0;
    for (std::size_t t = 1; t < prices.size(); ++t)
        total += std::max(0, prices[t] - prices[t - 1]);   // 只加上涨的那几天
    return total;
}

int main() {
    int n = 0;
    std::cin >> n;
    std::vector<int> prices(n);
    for (int& x : prices) std::cin >> x;
    std::cout << maxProfitI(prices) << '\n' << maxProfitII(prices) << '\n';
    return 0;
}
