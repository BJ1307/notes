// 在线销售考场版（C++）：读入 N 和 N 个报价，比较三种做法占事后最优的比例。
//   oracle：事后知道全部报价时的最优（动态规划，上限）
//   greedy：能卖就卖
//   bot：和 selling_exam.py 一样：头 8 人高于已见中位数就卖；之后用经验分布的门槛表，
//        在第 9、16、32、64…… 人时重算；对数报价的一阶自相关大于 0.7 时改成能卖就卖。
// 状态 s = 最近 9 人是否成交（最低位是上一个人）。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using Row = std::array<double, 512>;
constexpr double INF = std::numeric_limits<double>::infinity();

static bool can_accept(int s) {  // 最近 2 人最多成交 1 次，最近 9 人最多成交 4 次
    return __builtin_popcount(s & 3) <= 1 and __builtin_popcount(s) <= 4;
}

static double oracle(const std::vector<double>& p) {
    Row V{}, W{};
    for (int t = int(p.size()) - 1; t >= 0; --t) {
        for (int s = 0; s < 512; ++s) {
            int s0 = (s << 1) & 511, s1 = s0 | 1;
            W[s] = V[s0];
            if (can_accept(s)) W[s] = std::max(W[s], p[t] + V[s1]);
        }
        V = W;
    }
    return V[0];
}

// 用已见报价（经验分布）倒推 horizon 步，c[k][s] 是还剩 k+1 人时的门槛
static std::vector<Row> thresholds(std::vector<double> x, int horizon) {
    std::sort(x.begin(), x.end());
    int m = int(x.size());
    std::vector<double> tail(m + 1, 0.0);  // tail[i] = x[i] + ... + x[m-1]
    for (int i = m - 1; i >= 0; --i) tail[i] = tail[i + 1] + x[i];
    std::vector<Row> c(horizon);
    Row V{}, W{};
    for (int k = 0; k < horizon; ++k) {
        for (int s = 0; s < 512; ++s) {
            int s0 = (s << 1) & 511, s1 = s0 | 1;
            if (!can_accept(s)) { c[k][s] = INF; W[s] = V[s0]; continue; }
            double cost = V[s0] - V[s1];  // 用掉一个名额的机会成本
            int i = int(std::upper_bound(x.begin(), x.end(), cost) - x.begin());
            double gain = (tail[i] - cost * (m - i)) / m;  // E[(X - cost)^+]
            c[k][s] = cost;
            W[s] = V[s0] + gain;
        }
        V = W;
    }
    return c;
}

static double median(std::vector<double> v) {  // 偶数个时取中间两个的平均，和 np.median 一样
    std::sort(v.begin(), v.end());
    size_t m = v.size();
    return m % 2 ? v[m / 2] : (v[m / 2 - 1] + v[m / 2]) / 2;
}

static double lag1_corr(const std::vector<double>& p) {  // 对数报价的一阶自相关（皮尔逊）
    int m = int(p.size()) - 1;
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (int i = 0; i < m; ++i) {
        double a = std::log(p[i]), b = std::log(p[i + 1]);
        sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
    }
    double cov = sab - sa * sb / m, va = saa - sa * sa / m, vb = sbb - sb * sb / m;
    return cov / std::sqrt(va * vb);
}

int main() {
    int n;
    if (std::scanf("%d", &n) != 1) return 1;
    std::vector<double> p(n);
    for (auto& v : p)
        if (std::scanf("%lf", &v) != 1) return 1;

    double best = oracle(p), greedy = 0, bot = 0;
    int sg = 0, sb = 0;
    bool fill = false;
    std::vector<double> seen;
    std::vector<Row> c;
    for (int t = 1; t <= n; ++t) {
        double price = p[t - 1];
        seen.push_back(price);
        if (can_accept(sg)) { greedy += price; sg = ((sg << 1) | 1) & 511; }
        else sg = (sg << 1) & 511;

        bool a = false;
        if (can_accept(sb)) {
            if (t <= 8) {  // 刚开始：高于已见报价的中位数就卖
                a = price >= median(seen);
            } else {
                bool pow2 = t >= 16 and (t & (t - 1)) == 0;  // 16、32、64……
                if (c.empty() or pow2) {
                    fill = lag1_corr(seen) > 0.7;             // 强相关：能卖就卖
                    c = thresholds(seen, std::min(n - t + 1, 300));
                }
                int k = std::min(n - t, int(c.size()) - 1);
                a = fill ? true : price >= c[k][sb];
            }
        }
        if (a) bot += price;
        sb = ((sb << 1) | int(a)) & 511;
    }
    std::printf("事后最优 %.2f\n能卖就卖 %.4f\n考场版 bot %.4f\n", best / n, greedy / best, bot / best);
    return 0;
}
