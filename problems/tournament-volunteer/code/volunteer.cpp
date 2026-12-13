// 45 人锦标赛要不要报名：对称均衡的动态规划（和 Python 版本同一个模型）。
// 用法：volunteer    输出：第 1 轮的均衡报名概率、第 1 轮每人的胜率、几个状态下的报名概率
#include <cstdio>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>
#include <algorithm>

struct Val { double v, W, D; };
std::map<std::tuple<int, int, int>, Val> memo;

double pmf(int n, int x, double v) {                       // 二项分布
    double lc = std::lgamma(n + 1.0) - std::lgamma(x + 1.0) - std::lgamma(n - x + 1.0);
    if (v <= 0) return x == 0 ? 1 : 0;
    if (v >= 1) return x == n ? 1 : 0;
    return std::exp(lc + x * std::log(v) + (n - x) * std::log(1 - v));
}

Val state(int r, int m, int d);

double pay(int r, int m, int d, double v, int me) {        // 池子里的“我”报名（me=1）或不报名的胜率
    int s = 5 - d; double tot = 0;
    for (int x = 0; x <= m - 1; ++x) {
        double px = pmf(m - 1, x, v);
        int V = x + me, sel = std::min(V, s), k = sel + d;
        Val nx = state(r + 1, m - sel, k > 0 ? 1 : 0);
        if (me) { double p = double(sel) / V; tot += px * (p * nx.D / k + (1 - p) * nx.W); }
        else tot += px * nx.W;
    }
    return tot;
}

Val state(int r, int m, int d) {
    if (r > 5) return {0, 0, 1};
    auto key = std::make_tuple(r, m, d);
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    double v;
    auto gain = [&](double vv) { return pay(r, m, d, vv, 1) - pay(r, m, d, vv, 0); };
    if (m == 0) v = 0;
    else if (gain(1.0) >= 0) v = 1;
    else if (gain(0.0) <= 0) v = 0;
    else { double lo = 0, hi = 1; for (int i = 0; i < 60; ++i) { double mid = (lo + hi) / 2; if (gain(mid) > 0) lo = mid; else hi = mid; } v = lo; }
    double W = m == 0 ? 0 : (v > 0 ? pay(r, m, d, v, 1) : pay(r, m, d, v, 0));
    double D = 0;
    if (d) for (int x = 0; x <= m; ++x) { int sel = std::min(x, 4); D += pmf(m, x, v) * state(r + 1, m - sel, 1).D / (sel + 1); }
    return memo[key] = {v, W, D};
}

int main(int argc, char**) {
    if (argc > 1) return 1;
    Val s1 = state(1, 45, 0);
    std::printf("round1 %.6f %.6f\n", s1.v, s1.W);
    int st[][3] = {{2, 44, 1}, {3, 44, 1}, {4, 44, 1}, {5, 40, 1}};
    for (auto& a : st) std::printf("state %d %d %d %.4f\n", a[0], a[1], a[2], state(a[0], a[1], a[2]).v);
}
