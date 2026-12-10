// 第 43 题：回测赚钱、实盘不赚钱。和 bt.py 完全相同的玩具引擎（同一个随机数序列，数字一致）。
// 输入一行模式：
//   waterfall     五种情形逐项打开问题：0 回测原样 → 1 去掉前视 → 2 延迟 → 3 手续费 → 4 冲击
//   capacity      实盘设置下，规模 q 从小到大的收益率和夏普
//   evidence      只用"实盘记录"能看到的东西排查：信号差异、IC 衰减、每单位换手成本、冲击斜率
//   overfit       M 个没有预测力的策略里挑最好的，样本内 vs 样本外
#include <cmath>      // std::sqrt, std::log, std::cos, std::abs, std::acos
#include <cstdint>    // std::uint64_t
#include <cstdio>     // std::printf
#include <iostream>   // std::cin
#include <string>
#include <vector>

const double PI = std::acos(-1.0);                          // π

// ---------- 随机数：splitmix64 + Box–Muller ----------
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {                                   // 无符号整数溢出按 2^64 取模，是良定义的
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double normal() {                                        // 两个均匀数变一个标准正态
        const double u1 = (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53;   // (0, 1]
        const double u2 = static_cast<double>(next() >> 11) * 0x1.0p-53;           // [0, 1)
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

struct Params {
    int N = 50, T = 5040;
    double rho = 0.6, beta = 0.018, sigma = 0.01, kappa = 0.009, fee = 0.0001, impact = 0.5, q = 0.03;
    std::uint64_t seed = 20261210;
};

// 二维数组用一维 vector 存：第 t 行第 a 列在下标 t*N + a
using Grid = std::vector<double>;

struct Market { Grid f, r, e; };

Market make_market(const Params& p) {
    const int R = p.T + 1;
    Market m{Grid(R * p.N), Grid(R * p.N, 0.0), Grid(R * p.N)};
    Grid u(R * p.N);
    SplitMix64 rng(p.seed);
    for (int t = 0; t < R; ++t)
        for (int a = 0; a < p.N; ++a) {                      // 顺序和 Python 的 reshape(T+1, N, 2) 一致
            u[t * p.N + a] = rng.normal();
            m.e[t * p.N + a] = rng.normal();
        }
    const double s = std::sqrt(1 - p.rho * p.rho);
    for (int a = 0; a < p.N; ++a) m.f[a] = u[a];
    for (int t = 1; t < R; ++t)
        for (int a = 0; a < p.N; ++a) {
            m.f[t * p.N + a] = p.rho * m.f[(t - 1) * p.N + a] + s * u[t * p.N + a];        // AR(1) 信号
            m.r[t * p.N + a] = p.sigma * (p.beta * m.f[(t - 1) * p.N + a] + m.e[t * p.N + a]); // 昨天的信号预测今天
        }
    return m;
}

// 第 t 天收盘决定、第 t+1 天持有的仓位
Grid positions(const Market& m, const Params& p, bool leak, int delay) {
    const int R = p.T + 1;
    Grid g = m.f;
    if (leak)                                                // 前视偏差：混进明天的噪声
        for (int t = 0; t + 1 < R; ++t)
            for (int a = 0; a < p.N; ++a) g[t * p.N + a] += p.kappa * m.e[(t + 1) * p.N + a];
    Grid w(R * p.N, 0.0);
    for (int t = delay; t < R; ++t)
        for (int a = 0; a < p.N; ++a) w[t * p.N + a] = g[(t - delay) * p.N + a] / p.N;
    return w;
}

struct Daily { std::vector<double> net, fees, imp, turnover; };

Daily pnl_series(const Grid& w, const Market& m, const Params& p, double fee, double q) {
    Daily d;
    for (int t = 0; t < p.T; ++t) {                          // 第 t 天调仓，赚第 t+1 天的收益
        double gross = 0, to = 0, i15 = 0;
        for (int a = 0; a < p.N; ++a) {
            gross += w[t * p.N + a] * m.r[(t + 1) * p.N + a];
            const double prev = t > 0 ? w[(t - 1) * p.N + a] : 0.0;
            const double dw = std::abs(w[t * p.N + a] - prev);
            to += dw;
            i15 += dw * std::sqrt(dw);                       // |Δw|^1.5
        }
        const double fees = fee * to;
        const double imp = p.impact * p.sigma * std::sqrt(q) * i15;   // 平方根律
        d.net.push_back(gross - fees - imp);
        d.fees.push_back(fees); d.imp.push_back(imp); d.turnover.push_back(to);
    }
    return d;
}

double mean(const std::vector<double>& x) { double s = 0; for (double v : x) s += v; return s / x.size(); }
double sd(const std::vector<double>& x) {                    // 样本标准差（除以 n−1），两遍算法更准
    const double mu = mean(x); double s = 0;
    for (double v : x) s += (v - mu) * (v - mu);
    return std::sqrt(s / (x.size() - 1));
}
double sharpe(const std::vector<double>& x, double per_year = 252) { return mean(x) / sd(x) * std::sqrt(per_year); }
double corr(const std::vector<double>& x, const std::vector<double>& y) {
    const double mx = mean(x), my = mean(y); double sxy = 0, sxx = 0, syy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) * (x[i] - mx); syy += (y[i] - my) * (y[i] - my);
    }
    return sxy / std::sqrt(sxx * syy);
}

int main() {
    std::string mode;
    std::cin >> mode;
    Params p;
    if (mode == "waterfall") {
        Market m = make_market(p);
        struct Case { const char* name; bool leak; int delay; double fee, q; };
        const Case cases[] = {{"0_backtest", true, 0, 0, 0}, {"1_no_leak", false, 0, 0, 0}, {"2_delay", false, 1, 0, 0},
                              {"3_fees", false, 1, p.fee, 0}, {"4_impact", false, 1, p.fee, p.q}};
        for (const Case& c : cases) {
            Daily d = pnl_series(positions(m, p, c.leak, c.delay), m, p, c.fee, c.q);
            std::printf("%-11s ret %+.6f vol %.6f sharpe %+.4f turnover %.4f\n", c.name,
                        mean(d.net) * 252, sd(d.net) * std::sqrt(252.0), sharpe(d.net), mean(d.turnover));
        }
    } else if (mode == "capacity") {
        Market m = make_market(p);
        Grid w = positions(m, p, false, 1);
        for (double q : {0.0, 0.001, 0.002, 0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.05}) {
            Daily d = pnl_series(w, m, p, p.fee, q);
            std::printf("q %.3f ret %+.6f sharpe %+.4f\n", q, mean(d.net) * 252, sharpe(d.net));
        }
    } else if (mode == "evidence") {
        Market m = make_market(p);
        const int R = p.T + 1;
        // 第 1 步：回测信号 − 实盘信号，和下一天收益的相关
        std::vector<double> diff, nxt;
        for (int t = 0; t + 1 < R; ++t)
            for (int a = 0; a < p.N; ++a) { diff.push_back(p.kappa * m.e[(t + 1) * p.N + a]); nxt.push_back(m.r[(t + 1) * p.N + a]); }
        std::printf("diff_corr_next %.6f\n", corr(diff, nxt));
        // 第 2 步：信号对未来第 k 天收益的 IC
        for (int k = 1; k <= 4; ++k) {
            std::vector<double> x, y;
            for (int t = 0; t + k < R; ++t)
                for (int a = 0; a < p.N; ++a) { x.push_back(m.f[t * p.N + a]); y.push_back(m.r[(t + k) * p.N + a]); }
            std::printf("ic_lag%d %.6f\n", k, corr(x, y));
        }
        // 第 3 步：每换手 1 元付了多少
        Grid w = positions(m, p, false, 1);
        Daily d = pnl_series(w, m, p, p.fee, p.q);
        double cost = 0, to = 0;
        for (int t = 0; t < p.T; ++t) { cost += d.fees[t] + d.imp[t]; to += d.turnover[t]; }
        std::printf("cost_per_turnover_bps %.6f\n", cost / to * 1e4);
        // 第 4 步：冲击回归。先数出有多少笔成交，再按同样顺序生成测量噪声
        std::vector<double> xs;
        for (int t = 0; t < p.T; ++t)
            for (int a = 0; a < p.N; ++a) {
                const double prev = t > 0 ? w[(t - 1) * p.N + a] : 0.0;
                const double dw = std::abs(w[t * p.N + a] - prev);
                if (dw > 1e-6) xs.push_back(std::sqrt(p.q * dw));
            }
        SplitMix64 noise(p.seed + 1);
        double sxy = 0, sxx = 0;
        for (double x : xs) {
            const double y = p.impact * p.sigma * x + noise.normal() * 2e-4;
            sxy += x * y; sxx += x * x;
        }
        std::printf("impact_slope %.6f true %.6f\n", sxy / sxx, p.impact * p.sigma);
    } else if (mode == "overfit") {
        for (int M : {1, 10, 100, 1000}) {
            const int m_is = 60, m_oos = 60, trials = 200;
            double top = 0, after = 0;
            for (int k = 0; k < trials; ++k) {
                SplitMix64 rng(7ULL * 1000003ULL + static_cast<std::uint64_t>(M) * 1009ULL + k);
                std::vector<std::vector<double>> z(M, std::vector<double>(m_is + m_oos));
                for (auto& row : z) for (double& v : row) v = rng.normal();
                int best = 0; double best_s = -1e300;
                for (int j = 0; j < M; ++j) {
                    std::vector<double> is(z[j].begin(), z[j].begin() + m_is);
                    const double s = sharpe(is, 12);
                    if (s > best_s) { best_s = s; best = j; }
                }
                std::vector<double> oos(z[best].begin() + m_is, z[best].end());
                top += best_s; after += sharpe(oos, 12);
            }
            std::printf("M %d best_in_sample %+.4f its_out_of_sample %+.4f\n", M, top / trials, after / trials);
        }
    }
    return 0;
}
