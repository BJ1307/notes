// 急救车案例的 C++ 考场版：Erlang C 排队公式、MEXCLP 边际收益、贪心地加车。
// 编译运行：g++ -std=c++17 -O2 -Wall -Wextra -o ambulance ambulance_exam.cpp && ./ambulance < input.txt
// 输入：第一行 片区数 n、要加的车数 m、忙的概率 q；第二行 n 个加权需求 w；
//       第三行 n 个现有覆盖车数 k；之后 n 行 n 列的 0/1 覆盖矩阵（片区 i 能否被站点 j 及时到达）。
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

double erlang_c(double a, int n) {                    // 负载 a、n 辆车：来了要等的概率
    double term = 1.0, s = 1.0;                       // term 依次是 a^k / k!
    for (int k = 1; k < n; ++k) {
        term *= a / k;
        s += term;
    }
    term *= a / n;                                    // a^n / n!
    const double tail = term * n / (n - a);
    return tail / (s + tail);
}

std::vector<double> mexclp_gain(const std::vector<double>& w, const std::vector<int>& k,
                                const std::vector<std::vector<int>>& cover, double q) {
    const std::size_t n = w.size();
    std::vector<double> g(n, 0.0);                    // g[j]：在站点 j 加一辆车的收益
    for (std::size_t i = 0; i < n; ++i) {
        const double add = w[i] * std::pow(q, k[i]) * (1.0 - q);   // 片区 i 多一辆覆盖车的收益
        for (std::size_t j = 0; j < n; ++j)
            if (cover[i][j]) g[j] += add;
    }
    return g;
}

int main() {
    std::size_t n = 0;
    int m = 0;
    double q = 0.0;
    std::cin >> n >> m >> q;
    std::vector<double> w(n);
    std::vector<int> k(n);
    std::vector<std::vector<int>> cover(n, std::vector<int>(n));
    for (double& v : w) std::cin >> v;
    for (int& v : k) std::cin >> v;
    for (auto& row : cover)
        for (int& v : row) std::cin >> v;

    for (int step = 0; step < m; ++step) {            // 贪心：每次加到收益最大的站点
        const std::vector<double> g = mexclp_gain(w, k, cover, q);
        std::size_t best = 0;
        for (std::size_t j = 1; j < n; ++j)
            if (g[j] > g[best]) best = j;
        std::printf("pick %zu %.8f\n", best, g[best]);
        for (std::size_t i = 0; i < n; ++i) k[i] += cover[i][best];   // 能被这个站点覆盖的片区多一辆
    }
    for (double a : {40.0, 45.0, 48.0, 52.0}) std::printf("erlang %.0f %.8f\n", a, erlang_c(a, 55));
}
