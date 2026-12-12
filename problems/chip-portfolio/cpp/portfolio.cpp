// 筹码投资组合：第 1、3 问的整数仓位，暴力穷举 E[ln W]。和 code/exam.py、code/portfolio.py 的结果逐位一致。
// 编译：g++ -O2 -std=c++17 portfolio.cpp -o portfolio
#include <cmath>
#include <cstdio>
#include <vector>

struct Problem {
    std::vector<double> price;                // 每个产品的价格
    std::vector<std::vector<double>> pay;     // pay[s][i]：第 s 种结果下第 i 个产品付多少
    std::vector<double> prob;                 // 每种结果的概率
    std::vector<int> lo, hi;                  // 每个产品仓位的搜索范围（负数是卖出）
};

// 递归地穷举每个产品的整数仓位；cash ≥ 0（不能透支），每种结果下财富 > 0
void search(const Problem& P, double W0, std::vector<int>& n, int i, double& best, std::vector<int>& arg) {
    if (i == (int)n.size()) {
        double cash = W0;
        for (size_t k = 0; k < n.size(); ++k) cash -= n[k] * P.price[k];
        if (cash < -1e-9) return;
        double v = 0;
        for (size_t s = 0; s < P.prob.size(); ++s) {
            double w = cash;
            for (size_t k = 0; k < n.size(); ++k) w += n[k] * P.pay[s][k];
            if (w <= 0) return;
            v += P.prob[s] * std::log(w);
        }
        if (v > best) { best = v; arg = n; }
        return;
    }
    for (int x = P.lo[i]; x <= P.hi[i]; ++x) { n[i] = x; search(P, W0, n, i + 1, best, arg); }
}

void solve(const char* name, const Problem& P, double W0) {
    std::vector<int> n(P.price.size()), arg;
    double best = -1e300;
    search(P, W0, n, 0, best, arg);
    std::printf("%s:", name);
    for (int x : arg) std::printf(" %d", x);
    std::printf("  CE = %.2f\n", std::exp(best));
}

int main() {
    Problem q1{{0.48, 2.25, 3.75, 19}, {}, {}, {-5, 0, -25, 0}, {5, 20, 0, 10}};   // 硬币、d4、d6、无风险
    for (int c = 0; c <= 1; ++c)
        for (int a = 1; a <= 4; ++a)
            for (int b = 1; b <= 6; ++b) { q1.pay.push_back({double(c), double(a), double(b), 20}); q1.prob.push_back(1.0 / 48); }
    solve("Q1 coin d4 d6 rf", q1, 100);                                        // 0 12 -16 7  CE = 109.66

    Problem q3{{3.2, 15.5, 19}, {}, {}, {80, -30, 0}, {160, -5, 5}};            // X、X²、无风险（不借钱）
    for (int x = 1; x <= 6; ++x) { q3.pay.push_back({double(x), double(x * x), 20}); q3.prob.push_back(1.0 / 6); }
    solve("Q3 X X2 rf", q3, 100);                                              // 118 -18 0  CE = 131.71
}
