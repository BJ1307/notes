// 奖品期望 100 的密封报价：纯策略均衡、对手 U(50,100) 时的最优报价、
// 承诺均匀分布 / 两点分布时的最优，以及无限制承诺的上界（对每个整数 K 算 U(K)）。
// 输出：ne b c ... / fu1 报价 收益 / uniform_opt 收益 a b / uniform_rob 收益 a b / two 收益 x y / bound K 收益
#include <cstdio>
#include <vector>
#include <algorithm>

const int V = 100, MAXB = 101;
int you(int b, int c) { return b >= c ? V - b : 0; }
int opp(int b, int c) { return c > b ? V - c : 0; }

// 你按 dist（报价 → 权重，整数）承诺；对手挑最优报价。返回对你最好 / 最差的收益（除以总权重）
void respond(const std::vector<std::pair<int, int>>& dist, double& hi, double& lo) {
    long tot = 0;
    for (auto& d : dist) tot += d.second;
    long best = -1;
    std::vector<int> brs;
    for (int c = 0; c <= MAXB; ++c) {
        long v = 0;
        for (auto& d : dist) v += (long)d.second * opp(d.first, c);
        if (v > best) { best = v; brs.clear(); }
        if (v == best) brs.push_back(c);
    }
    hi = -1e18; lo = 1e18;
    for (int c : brs) {
        long m = 0;
        for (auto& d : dist) m += (long)d.second * you(d.first, c);
        hi = std::max(hi, double(m) / tot); lo = std::min(lo, double(m) / tot);
    }
}

int main() {
    std::printf("ne");
    for (int b = 0; b <= MAXB; ++b)
        for (int c = 0; c <= MAXB; ++c) {
            bool ok = true;
            for (int x = 0; x <= MAXB && ok; ++x) if (you(x, c) > you(b, c)) ok = false;
            for (int y = 0; y <= MAXB && ok; ++y) if (opp(b, y) > opp(b, c)) ok = false;
            if (ok) std::printf(" %d,%d", b, c);
        }
    std::printf("\n");
    // 第 3 题：对手 U(50,100)，你的收益 × 51 = Σ_c you(b, c)
    int bestS = -1;
    for (int b = 0; b <= MAXB; ++b) {
        int s = 0;
        for (int c = 50; c <= 100; ++c) s += you(b, c);
        bestS = std::max(bestS, s);
    }
    for (int b = 0; b <= MAXB; ++b) {
        int s = 0;
        for (int c = 50; c <= 100; ++c) s += you(b, c);
        if (s == bestS) std::printf("fu1 %d %.9f\n", b, s / 51.0);
    }
    // 第 4(1) 题：所有 U(a, b)
    double oh = -1, rh = -1; int oa = 0, ob = 0, ra = 0, rb = 0;
    for (int a = 0; a <= V; ++a)
        for (int b = a; b <= V; ++b) {
            std::vector<std::pair<int, int>> d;
            for (int x = a; x <= b; ++x) d.push_back({x, 1});
            double hi, lo;
            respond(d, hi, lo);
            if (hi > oh + 1e-12) { oh = hi; oa = a; ob = b; }
            if (lo > rh + 1e-12) { rh = lo; ra = a; rb = b; }
        }
    std::printf("uniform_opt %.9f %d %d\nuniform_rob %.9f %d %d\n", oh, oa, ob, rh, ra, rb);
    // 第 4(2) 题：两个报价各 1/2
    double th = -1; int tx = 0, ty = 0;
    for (int x = 0; x <= V; ++x)
        for (int y = x + 1; y <= V; ++y) {
            double hi, lo;
            respond({{x, 1}, {y, 1}}, hi, lo);
            if (lo > th + 1e-12) { th = lo; tx = x; ty = y; }
        }
    std::printf("two %.9f %d %d\n", th, tx, ty);
    // Extra：U(K) = Σ_{c=2}^{100} [min(1, K/(100 − c)) − K/99]
    double bu = -1; int bk = 0;
    for (int K = 1; K < 100; ++K) {
        double u = 0;
        for (int c = 2; c <= V; ++c) u += (c < V ? std::min(1.0, double(K) / (V - c)) : 1.0) - K / 99.0;
        if (u > bu) { bu = u; bk = K; }
    }
    std::printf("bound %d %.9f\n", bk, bu);
}
