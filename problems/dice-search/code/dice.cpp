// 骰子游戏：10 个看不出区别的骰子 d10、d20、……、d100。每掷一次 1 块，第一次掷出 60 得 100 块。
// 也可以对一个骰子 "roll everything"：付它的面数，拿到 1 到面数的全部数字（面数 ≥ 60 就一定拿到 60）。
//
// 用法：dice <策略> <局数> <种子> [从第几局开始]
//   策略 naive / interview / myopic / index / cindex / table；第 4 个参数是从第几局开始
//   每局输出一行：总花费（掷骰子的钱 + roll everything 的钱） 掷了几次 是否中途放弃
//   table：输出指数表 R*(L, k)（L 是“已知面数至少 10L”，k 是掷过的次数）
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

const int D = 10;           // 骰子个数；面数是 10v，v = 1..10
const int KMAX = 240;       // 指数表里掷过的次数的上限
const double REWARD = 100;

// ---------- 单个骰子的指数（假设各骰子独立、面数在 10..100 里均匀） ----------
// 状态 (L, k)：掷过 k 次，最大的数落在 (10(L−1), 10L]，所以面数 ≥ 10L；没掷过时 L = 0、k = 0。
// 后验 ∝ (10v)^(−k)，v ≥ max(L, 1)。
// 给定奖金 R：W(L,k) = max(0, −1 + P(这次出 60)·R + Σ P(落在第 c 段)·W(max(L,c), k+1))。
// 指数 R*(L,k) = 使 W(L,k) > 0 的最小 R：用这个骰子“每中一次平均要花多少钱”的最好估计。
std::vector<std::array<double, KMAX + 1>> RSTAR(D + 1);

void posterior_indep(int L, int k, double* post) {             // 独立先验下的后验
    double s = 0;
    for (int v = 1; v <= D; ++v) {
        post[v] = v >= std::max(L, 1) ? std::pow((double)std::max(L, 1) / v, k) : 0.0;
        s += post[v];
    }
    for (int v = 1; v <= D; ++v) post[v] /= s;
}

void build_index() {
    // 先把每个状态的转移概率算好：p60 = 出 60 的概率，pc[c] = 落在第 c 段（不含 60）的概率
    static double p60[D + 1][KMAX + 1], pc[D + 1][KMAX + 1][D + 1];
    for (int L = 0; L <= D; ++L)
        for (int k = 0; k <= KMAX; ++k) {
            double post[D + 1];
            posterior_indep(L, k, post);
            p60[L][k] = 0;
            for (int c = 1; c <= D; ++c) pc[L][k][c] = 0;
            for (int v = 1; v <= D; ++v) {
                if (v >= 6) p60[L][k] += post[v] / (10.0 * v);
                for (int c = 1; c <= v; ++c) pc[L][k][c] += post[v] * (c == 6 ? 9.0 : 10.0) / (10.0 * v);
            }
        }
    for (int L = 0; L <= D; ++L) RSTAR[L].fill(1e9);
    static double W[D + 1][KMAX + 2];
    for (double R = 55.0; R <= 400.0; R += 0.05) {             // 从小到大扫奖金 R
        for (int L = 0; L <= D; ++L) W[L][KMAX + 1] = (L >= 6) ? std::max(0.0, R - 10.0 * L) : 0.0;
        for (int k = KMAX; k >= 0; --k)
            for (int L = 0; L <= D; ++L) {
                double cont = -1 + p60[L][k] * R;
                for (int c = 1; c <= D; ++c)
                    if (pc[L][k][c] > 0) cont += pc[L][k][c] * W[std::max(L, c)][k + 1];
                W[L][k] = std::max(0.0, cont);
                if (W[L][k] > 1e-9 && RSTAR[L][k] > 1e8) RSTAR[L][k] = R;
            }
    }
}

double rstar(int L, int k) { return RSTAR[L][std::min(k, KMAX)]; }

// ---------- 真实游戏：面数是 1..10 的一个随机排列 ----------
struct State {
    int L[D], k[D];
    double cost = 0;
    int rolls = 0;
};

// 精确的后验边际：P(第 j 个骰子是 10v | 所有观察)，用“哪些面数已经分配出去”的子集动态规划
void marginals(const State& s, double post[D][D + 1]) {
    double w[D][D + 1];
    for (int j = 0; j < D; ++j) {
        int lo = std::max(s.L[j], 1);
        for (int v = 1; v <= D; ++v) w[j][v] = v >= lo ? std::pow((double)lo / v, s.k[j]) : 0.0;
    }
    static double F[D + 1][1 << D], G[D + 1][1 << D];
    for (int j = 0; j <= D; ++j)
        for (int m = 0; m < (1 << D); ++m) F[j][m] = G[j][m] = 0;
    F[0][0] = 1;
    for (int j = 0; j < D; ++j)
        for (int m = 0; m < (1 << D); ++m)
            if (F[j][m] > 0)
                for (int v = 1; v <= D; ++v)
                    if (!(m >> (v - 1) & 1)) F[j + 1][m | 1 << (v - 1)] += F[j][m] * w[j][v];
    G[D][(1 << D) - 1] = 1;
    for (int j = D - 1; j >= 0; --j)
        for (int m = 0; m < (1 << D); ++m) {
            if (__builtin_popcount(m) != j) continue;
            double t = 0;
            for (int v = 1; v <= D; ++v)
                if (!(m >> (v - 1) & 1)) t += w[j][v] * G[j + 1][m | 1 << (v - 1)];
            G[j][m] = t;
        }
    for (int j = 0; j < D; ++j) {
        double z = 0;
        for (int v = 1; v <= D; ++v) post[j][v] = 0;
        for (int m = 0; m < (1 << D); ++m) {
            if (__builtin_popcount(m) != j || F[j][m] == 0) continue;
            for (int v = 1; v <= D; ++v)
                if (!(m >> (v - 1) & 1)) post[j][v] += F[j][m] * w[j][v] * G[j + 1][m | 1 << (v - 1)];
        }
        for (int v = 1; v <= D; ++v) z += post[j][v];
        for (int v = 1; v <= D; ++v) post[j][v] /= z;
    }
}

// 掷一次第 j 个骰子、点数是 r，更新状态；返回是否出了 60
bool roll(State& s, int j, int r) {
    s.cost += 1; s.rolls += 1;
    if (r == 60) return true;
    s.k[j] += 1;
    s.L[j] = std::max(s.L[j], (r + 9) / 10);
    return false;
}

int pick_index(const State& s) {                                // 指数最小的骰子
    int best = 0; double bv = 1e18;
    for (int j = 0; j < D; ++j) {
        double v = rstar(s.L[j], s.k[j]);
        if (v < bv - 1e-12) { bv = v; best = j; }
    }
    return best;
}

// 用一个任意的先验 pi[v]（这里是排列后验里这个骰子的边际）算指数：
// 这个骰子以后的后验 ∝ pi[v] · v^(−k″)，v ≥ L″（k″ 是以后再掷的次数，L″ 是以后的最大段）。二分找 R*。
double index_from_prior(const double pi[D + 1], int L0) {
    const int KK = 60;
    static double p60[D + 1][KK + 1], pc[D + 1][KK + 1][D + 1];
    int vmin = D;
    for (int v = 1; v <= D; ++v) if (pi[v] > 1e-12) { vmin = v; break; }
    for (int L = 0; L <= D; ++L)
        for (int k = 0; k <= KK; ++k) {
            double post[D + 1], z = 0;
            for (int v = 1; v <= D; ++v) {
                post[v] = (v >= L && pi[v] > 0) ? pi[v] * std::pow((double)vmin / v, k) : 0.0;
                z += post[v];
            }
            p60[L][k] = 0;
            for (int c = 1; c <= D; ++c) pc[L][k][c] = 0;
            if (z <= 0) continue;
            for (int v = 1; v <= D; ++v) {
                double q = post[v] / z;
                if (q <= 0) continue;
                if (v >= 6) p60[L][k] += q / (10.0 * v);
                for (int c = 1; c <= v; ++c) pc[L][k][c] += q * (c == 6 ? 9.0 : 10.0) / (10.0 * v);
            }
        }
    double lo = 55, hi = 400;
    for (int it = 0; it < 22; ++it) {
        double R = 0.5 * (lo + hi);
        static double W[D + 1][KK + 2];
        for (int L = 0; L <= D; ++L) {
            int v = std::max(L, vmin);
            W[L][KK + 1] = v >= 6 ? std::max(0.0, R - 10.0 * v) : 0.0;
        }
        for (int k = KK; k >= 0; --k)
            for (int L = L0; L <= D; ++L) {
                double cont = -1 + p60[L][k] * R;
                for (int c = 1; c <= D; ++c)
                    if (pc[L][k][c] > 0) cont += pc[L][k][c] * W[std::max(L, c)][k + 1];
                W[L][k] = std::max(0.0, cont);
            }
        if (W[L0][0] > 1e-9) hi = R; else lo = R;
    }
    return hi;
}

int pick_cindex(const State& s) {
    // 先用独立指数挑出最小的 3 个，再用排列后验里的边际重新算它们的指数，选最小的
    std::vector<std::pair<double, int>> v;
    for (int j = 0; j < D; ++j) v.push_back({rstar(s.L[j], s.k[j]), j});
    std::sort(v.begin(), v.end());
    double post[D][D + 1];
    marginals(s, post);
    int best = v[0].second; double bv = 1e18;
    for (int i = 0; i < 3; ++i) {
        int j = v[i].second;
        double r = index_from_prior(post[j], s.L[j]);
        if (r < bv - 1e-9) { bv = r; best = j; }
    }
    return best;
}

int pick_myopic(const State& s) {                               // 这一掷出 60 的后验概率最大的骰子
    double post[D][D + 1];
    marginals(s, post);
    int best = 0; double bv = -1;
    for (int j = 0; j < D; ++j) {
        double p = 0;
        for (int v = 6; v <= D; ++v) p += post[j][v] / (10.0 * v);
        if (p > bv + 1e-15) { bv = p; best = j; }
    }
    return best;
}

int pick_interview(const State& s, bool& everything) {
    // 面经里的做法：掷出 51–70 的骰子是嫌疑（可能是 d60 或 d70），一直掷它；
    // 掷出 > 70 的排除；没有嫌疑时，先把没掷过的一个个掷一次，再按目前最大的数从大到小依次轮流掷
    // （每轮每个没排除的骰子掷一次）；嫌疑骰子掷满 8 次还没超过 70，就 roll everything。
    everything = false;
    int sus = -1;
    for (int j = 0; j < D; ++j)
        if (s.L[j] >= 6 && s.L[j] <= 7 && (sus < 0 || s.L[j] < s.L[sus] || (s.L[j] == s.L[sus] && s.k[j] > s.k[sus]))) sus = j;
    if (sus >= 0) {
        if (s.k[sus] >= 8) everything = true;
        return sus;
    }
    for (int j = 0; j < D; ++j)
        if (s.k[j] == 0) return j;
    int best = -1;                                              // 掷得最少的先掷；一样多时最大数大的先掷
    for (int j = 0; j < D; ++j) {
        if (s.L[j] > 7) continue;
        if (best < 0 || s.k[j] < s.k[best] || (s.k[j] == s.k[best] && s.L[j] > s.L[best])) best = j;
    }
    return best < 0 ? 0 : best;
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "index";
    int games = argc > 2 ? std::atoi(argv[2]) : 1000;
    unsigned long long seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1;
    int g0 = argc > 4 ? std::atoi(argv[4]) : 0;                 // 从第几局开始（方便分成几段并行跑）
    build_index();
    if (mode == "table") {
        for (int L = 0; L <= D; ++L) {
            std::printf("%d", L);
            for (int k = 0; k <= 60; ++k) std::printf(" %.2f", RSTAR[L][k] > 1e8 ? -1.0 : RSTAR[L][k]);
            std::printf("\n");
        }
        return 0;
    }
    bool trace = std::getenv("TRACE") != nullptr;               // 打印每一掷：骰子 真实面数 点数
    for (int g = g0; g < g0 + games; ++g) {
        std::mt19937_64 grng(seed * 1000003ULL + g);            // 同一局在不同策略下用同样的骰子和同样的点数
        int val[D];
        for (int j = 0; j < D; ++j) val[j] = j + 1;
        std::shuffle(val, val + D, grng);
        std::vector<std::vector<int>> pre(D, std::vector<int>(3000));
        for (int j = 0; j < D; ++j) for (int& r : pre[j]) r = 1 + (int)(grng() % (10ULL * val[j]));
        int used[D] = {0};
        State s;
        for (int j = 0; j < D; ++j) s.L[j] = s.k[j] = 0;
        bool quit = false;
        int found = -1;                                          // naive 用：找到的“至少 d60”的骰子
        for (int step = 0; step < 20000; ++step) {
            int j = 0; bool everything = false;
            if (mode == "naive") {
                for (int i = 0; i < D; ++i) if (s.L[i] >= 6) found = i;
                if (found >= 0) { j = found; everything = true; }
                else j = s.rolls % D;                            // 一个个轮流掷
            } else if (mode == "interview") j = pick_interview(s, everything);
            else if (mode == "myopic") j = pick_myopic(s);
            else if (mode == "index") {
                j = pick_index(s);
                if (rstar(s.L[j], s.k[j]) >= REWARD) { quit = true; break; }
            } else if (mode == "cindex") j = pick_cindex(s);
            if (everything) {
                if (trace) std::fprintf(stderr, "%d %d E\n", j, 10 * val[j]);
                s.cost += 10.0 * val[j];
                if (val[j] >= 6) break;
                continue;
            }
            int r = pre[j][used[j]++];
            if (trace) std::fprintf(stderr, "%d %d %d\n", j, 10 * val[j], r);
            if (roll(s, j, r)) break;
        }
        std::printf("%.0f %d %d\n", s.cost, s.rolls, quit ? 1 : 0);
    }
}
