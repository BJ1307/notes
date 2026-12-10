// 第 55 题：A 1000 人 100 人买，B 10000 人 1250 人买，p_A = p_B 吗？和 abtest.py 做同样的计算和模拟。
// 输入一行：模式
//   tests        z 检验、差的置信区间、卡方（含 Yates）、Fisher 精确检验、贝叶斯 P(p_B > p_A)
//   sim REPS     原假设下的误报率、真实 0.10 vs 0.125 时的检验力、每次来一批就看一次的误报率
#include <algorithm>  // std::lower_bound
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

const int NA = 1000, KA = 100, NB = 10000, KB = 1250;
const double Z975 = 1.959963984540054;

double phi(double z) { return 0.5 * (1 + std::erf(z / std::sqrt(2.0))); }
double two_sided_p(double z) { return 2 * (1 - phi(std::fabs(z))); }
double log_choose(int n, int k) { return std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0); }

struct SplitMix64 {
    std::uint64_t s;
    explicit SplitMix64(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53; }   // (0, 1]
};

// 合并比例的 z 统计量
double z_pooled(int ka, int na, int kb, int nb) {
    const double pool = static_cast<double>(ka + kb) / (na + nb);
    if (pool <= 0 || pool >= 1) return 0.0;
    return (static_cast<double>(kb) / nb - static_cast<double>(ka) / na) / std::sqrt(pool * (1 - pool) * (1.0 / na + 1.0 / nb));
}

void tests() {
    const double pa = static_cast<double>(KA) / NA, pb = static_cast<double>(KB) / NB;
    // 1. 两比例 z 检验
    const double z = z_pooled(KA, NA, KB, NB);
    std::printf("z %.12f p %.12f\n", z, two_sided_p(z));
    // 2. 差的置信区间（各用各的方差）
    const double se = std::sqrt(pa * (1 - pa) / NA + pb * (1 - pb) / NB);
    std::printf("ci %.12f %.12f\n", pb - pa - Z975 * se, pb - pa + Z975 * se);
    // 3. 卡方：期望频数 = 行和 × 列和 / 总数
    const double obs[2][2] = {{static_cast<double>(KA), static_cast<double>(NA - KA)}, {static_cast<double>(KB), static_cast<double>(NB - KB)}};
    const double row[2] = {static_cast<double>(NA), static_cast<double>(NB)};
    const double col[2] = {static_cast<double>(KA + KB), static_cast<double>(NA + NB - KA - KB)};
    const double tot = NA + NB;
    for (int yates = 0; yates < 2; ++yates) {
        double chi2 = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const double e = row[i] * col[j] / tot;
                const double d = std::fabs(obs[i][j] - e) - (yates ? 0.5 : 0.0);
                chi2 += d * d / e;
            }
        std::printf("chi2%s %.12f p %.12f\n", yates ? "_yates" : "", chi2, two_sided_p(std::sqrt(chi2)));
    }
    // 4. Fisher 精确检验：A 组买的人数服从超几何分布
    const int N = NA + NB, K = KA + KB;
    const int lo = std::max(0, NA - (N - K)), hi = std::min(K, NA);
    const double lc = log_choose(N, NA);
    std::vector<double> pm;
    for (int k = lo; k <= hi; ++k) pm.push_back(std::exp(log_choose(K, k) + log_choose(N - K, NA - k) - lc));
    const double p_obs = pm[KA - lo];
    double two = 0, one = 0;
    for (int k = lo; k <= hi; ++k) {
        if (pm[k - lo] <= p_obs * (1 + 1e-7)) two += pm[k - lo];
        if (k <= KA) one += pm[k - lo];
    }
    std::printf("fisher %.12f one %.12f\n", two, one);
    // 5. 贝叶斯：Beta 后验在网格上数值积分 P(p_B > p_A) = ∫ f_A(a)(1 − F_B(a)) da
    const int G = 300000;
    const double top = 0.3, dx = top / G;
    auto pdf = [&](double a, double b) {
        std::vector<double> lp(G);
        double mx = -1e300;
        for (int i = 0; i < G; ++i) {
            const double x = (i + 0.5) * dx;
            lp[i] = (a - 1) * std::log(x) + (b - 1) * std::log1p(-x);
            mx = std::max(mx, lp[i]);
        }
        double s = 0;
        for (int i = 0; i < G; ++i) { lp[i] = std::exp(lp[i] - mx); s += lp[i]; }
        for (int i = 0; i < G; ++i) lp[i] /= s * dx;
        return lp;
    };
    const auto fa = pdf(1 + KA, 1 + NA - KA), fb = pdf(1 + KB, 1 + NB - KB);
    double Fb = 0, prob = 0;
    for (int i = 0; i < G; ++i) { Fb += fb[i] * dx; prob += fa[i] * (1 - Fb) * dx; }
    std::printf("bayes %.12f\n", prob);
}

// 二项分布的累积分布表，逐项累加
std::vector<double> binom_cdf(int n, double p) {
    std::vector<double> c(n + 1);
    double s = 0;
    const double lp = std::log(p), lq = std::log(1 - p);
    for (int k = 0; k <= n; ++k) { s += std::exp(log_choose(n, k) + k * lp + (n - k) * lq); c[k] = s; }
    return c;
}

// 逆累积分布抽样：第一个 ≥ u 的位置
int draw(const std::vector<double>& cdf, double u) {
    const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
    return std::min(static_cast<int>(it - cdf.begin()), static_cast<int>(cdf.size()) - 1);
}

double simulate(double pa, double pb, int reps, std::uint64_t seed) {
    const auto ca = binom_cdf(NA, pa), cb = binom_cdf(NB, pb);
    SplitMix64 g(seed);
    int rej = 0;
    for (int r = 0; r < reps; ++r) {
        const int ka = draw(ca, g.uniform()), kb = draw(cb, g.uniform());
        rej += std::fabs(z_pooled(ka, NA, kb, NB)) > Z975;
    }
    return static_cast<double>(rej) / reps;
}

void peeking(double p, int reps, std::uint64_t seed, int looks = 10) {
    const int sa = NA / looks, sb = NB / looks;
    const auto ca = binom_cdf(sa, p), cb = binom_cdf(sb, p);
    SplitMix64 g(seed);
    int rej_any = 0, rej_last = 0;
    for (int r = 0; r < reps; ++r) {
        int ka = 0, kb = 0;
        bool hit = false, sig = false;
        for (int j = 0; j < looks; ++j) {
            ka += draw(ca, g.uniform()); kb += draw(cb, g.uniform());
            sig = std::fabs(z_pooled(ka, (j + 1) * sa, kb, (j + 1) * sb)) > Z975;
            hit = hit || sig;
        }
        rej_any += hit; rej_last += sig;
    }
    std::printf("peek_any %.6f peek_last %.6f\n", static_cast<double>(rej_any) / reps, static_cast<double>(rej_last) / reps);
}

int main() {
    std::string mode;
    std::cin >> mode;
    if (mode == "tests") tests();
    else if (mode == "sim") {
        int reps; std::cin >> reps;
        const double p0 = static_cast<double>(KA + KB) / (NA + NB);
        std::printf("h0 %.6f h1 %.6f\n", simulate(p0, p0, reps, 7), simulate(0.10, 0.125, reps, 8));
        peeking(p0, reps, 9);
    }
    return 0;
}
