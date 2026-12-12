// 3×3 递增格子游戏：精确动态规划 + 几种摆法的精确评估。
// 牌堆 1..NV 每个 COPIES 张（题目是 10 和 4）。每抽一张牌必须放进一个合法的空格：
// 同一行左边的牌比它小、右边的比它大，同一列上面的比它小、下面的比它大（只和已经放了的牌比）。放不下就结束。
// 计分：3 行、3 列、2 条对角线，填满的线得到这三个数之和。
// 编译：g++ -O2 -std=c++17 grid_dp.cpp -o grid_dp
// 运行：./grid_dp [NV COPIES [价值表输出文件]]
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

static int NV = 10, COPIES = 4;
static const int NC = 9;                                   // 格子按行编号 0..8
using State = uint64_t;                                    // 每格 4 位：0 = 空，1..10 = 牌面

inline int get(State s, int i) { return int((s >> (4 * i)) & 15); }
inline State put(State s, int i, int v) { return s | (State(v) << (4 * i)); }

static const int LINES[8][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8},      // 三行
                                {0, 3, 6}, {1, 4, 7}, {2, 5, 8},      // 三列
                                {0, 4, 8}, {2, 4, 6}};                // 主对角线、反对角线

int score(State s) {
    int tot = 0;
    for (auto& L : LINES) {
        int a = get(s, L[0]), b = get(s, L[1]), c = get(s, L[2]);
        if (a && b && c) tot += a + b + c;
    }
    return tot;
}

bool legal(State s, int cell, int v) {
    if (get(s, cell)) return false;
    int r = cell / 3, c = cell % 3;
    for (int j = 0; j < 3; ++j) {                          // 同一行
        int w = get(s, r * 3 + j);
        if (w && j < c && w >= v) return false;
        if (w && j > c && w <= v) return false;
    }
    for (int i = 0; i < 3; ++i) {                          // 同一列
        int w = get(s, i * 3 + c);
        if (w && i < r && w >= v) return false;
        if (w && i > r && w <= v) return false;
    }
    return true;
}

void counts(State s, int* cnt, int& k) {
    k = 0;
    for (int v = 0; v < 16; ++v) cnt[v] = 0;
    for (int i = 0; i < NC; ++i) if (get(s, i)) { cnt[get(s, i)]++; k++; }
}

// 最优价值：V(s) = Σ_v P(下一张是 v) × max_格子 V(s + v)，放不下时就是现在的分数
struct Solver {
    int sign;                                              // +1 让分数最大，-1 让分数最小（故意压分）
    std::unordered_map<State, double> memo;
    double V(State s) {
        auto it = memo.find(s);
        if (it != memo.end()) return it->second;
        int cnt[16], k;
        counts(s, cnt, k);
        double res = 0;
        if (k == NC) res = score(s);
        else {
            int left = NV * COPIES - k;
            for (int v = 1; v <= NV; ++v) {
                int c = COPIES - cnt[v];
                if (c <= 0) continue;
                double best = 0; bool any = false;
                for (int i = 0; i < NC; ++i)
                    if (legal(s, i, v)) {
                        double x = V(put(s, i, v));
                        if (!any || sign * x > sign * best) { best = x; any = true; }
                    }
                res += double(c) / left * (any ? best : score(s));
            }
        }
        return memo[s] = res;
    }
    int choose(State s, int v) {                           // 最优位置；-1 表示放不下
        int arg = -1; double best = 0;
        for (int i = 0; i < NC; ++i)
            if (legal(s, i, v)) {
                double x = V(put(s, i, v));
                if (arg < 0 || sign * x > sign * best) { best = x; arg = i; }
            }
        return arg;
    }
};

// ---------- 几种人能执行的摆法 ----------
static const double BAND[5] = {1.5, 3.0, 5.5, 8.0, 9.5};   // 按 i+j 的 5 条斜带：1-2、2-4、4-7、7-9、9-10 的中点
static const double BAND2[5] = {1.0, 3.0, 5.5, 8.0, 10.0}; // 两个角只留给 1 和 10
inline double gap(const double* t, int cell, int v) { return std::fabs(v - t[cell / 3 + cell % 3]); }

double survive_next(State s) {                             // 下一张牌还放得下的概率
    int cnt[16], k; counts(s, cnt, k);
    if (k == NC) return 1.0;
    int ok = 0;
    for (int v = 1; v <= NV; ++v) {
        int c = COPIES - cnt[v]; if (c <= 0) continue;
        for (int i = 0; i < NC; ++i) if (legal(s, i, v)) { ok += c; break; }
    }
    return double(ok) / (NV * COPIES - k);
}

double coverage(State s) {                                 // 剩下的牌：有地方放算 1，有两个以上地方放再加 0.5，按张数加权
    int cnt[16], k; counts(s, cnt, k);
    double f = 0;
    for (int v = 1; v <= NV; ++v) {
        int c = COPIES - cnt[v], n = 0; if (c <= 0) continue;
        for (int i = 0; i < NC; ++i) n += legal(s, i, v);
        f += c * ((n >= 1) + 0.5 * (n >= 2));
    }
    return f;
}

using Moves = std::vector<std::pair<int, double>>;         // (格子, 概率)；空 = 放不下

Moves policy(const std::string& n, State s, int v, Solver& mx) {
    std::vector<int> L;
    for (int i = 0; i < NC; ++i) if (legal(s, i, v)) L.push_back(i);
    if (L.empty()) return {};
    auto pick = [&](auto key) { int a = L[0]; for (int i : L) if (key(i) < key(a) - 1e-12) a = i; return Moves{{a, 1.0}}; };
    if (n == "optimal") return {{mx.choose(s, v), 1.0}};
    if (n == "random") { Moves m; for (int i : L) m.push_back({i, 1.0 / L.size()}); return m; }
    if (n == "diagfirst")                                  // 先占对角线（四角 + 中心），对角线放不下才放边上；同类里按斜带
        return pick([&](int i) { return (i % 2 ? 100 : 0) + gap(BAND, i, v); });
    if (n == "band") return pick([&](int i) { return gap(BAND, i, v); });
    if (n == "lookahead")                                  // 下一张最容易放下；一样就按斜带
        return pick([&](int i) { return -survive_next(put(s, i, v)) * 1000 + gap(BAND, i, v); });
    if (n == "cover")                                      // 覆盖 − 3 × 离斜带的距离 + 0.3 × 现在的分数
        return pick([&](int i) { State t = put(s, i, v); return -coverage(t) + 3 * gap(BAND2, i, v) - 0.3 * score(t); });
    std::fprintf(stderr, "unknown policy %s\n", n.c_str()); std::exit(1);
}

struct Result {
    double ev = 0, ev2 = 0, pfull = 0;
    std::map<int, double> hist;                            // 分数分布
    std::array<double, 8> pline{}, sline{};                // 每条线填满的概率、填满时的平均和 × 概率
    std::array<double, 10> nfilled{};                      // 结束时放了几张
    std::array<double, 9> cellp{}, cellv{};
    std::array<std::array<double, 9>, 11> where{};         // 牌面 v 最后在哪一格（概率）
};

Result forward(const std::string& name, Solver& mx) {      // 按放了几张一层一层推概率，得到精确分布
    Result R;
    std::map<State, double> layer{{0, 1.0}};
    auto finish = [&](State s, double p) {
        int sc = score(s), k = 0;
        R.hist[sc] += p; R.ev += p * sc; R.ev2 += p * sc * sc;
        for (int i = 0; i < NC; ++i) if (get(s, i)) { k++; R.cellp[i] += p; R.cellv[i] += p * get(s, i); R.where[get(s, i)][i] += p; }
        R.nfilled[k] += p; if (k == NC) R.pfull += p;
        for (int l = 0; l < 8; ++l) {
            int a = get(s, LINES[l][0]), b = get(s, LINES[l][1]), c = get(s, LINES[l][2]);
            if (a && b && c) { R.pline[l] += p; R.sline[l] += p * (a + b + c); }
        }
    };
    for (int k = 0; k <= NC; ++k) {
        std::map<State, double> next;
        for (auto& [s, p] : layer) {
            if (k == NC) { finish(s, p); continue; }
            int cnt[16], kk; counts(s, cnt, kk);
            int left = NV * COPIES - k;
            for (int v = 1; v <= NV; ++v) {
                int c = COPIES - cnt[v]; if (c <= 0) continue;
                double q = p * c / left;
                Moves m = policy(name, s, v, mx);
                if (m.empty()) finish(s, q);
                else for (auto& [i, w] : m) next[put(s, i, v)] += q * w;
            }
        }
        layer.swap(next);
    }
    return R;
}

int main(int argc, char** argv) {
    if (argc >= 3) { NV = std::atoi(argv[1]); COPIES = std::atoi(argv[2]); }
    Solver mx{+1}, mn{-1};
    double vmax = mx.V(0), vmin = mn.V(0);
    if (argc >= 4) {                                       // 把最优价值表写成二进制（状态 uint64 + 价值 double）
        FILE* f = std::fopen(argv[3], "wb");
        for (auto& [k, v] : mx.memo) { std::fwrite(&k, 8, 1, f); std::fwrite(&v, 8, 1, f); }
        std::fclose(f);
    }
    std::printf("NV %d COPIES %d\nEV_max %.6f\nEV_min %.6f\nstates %zu\n", NV, COPIES, vmax, vmin, mx.memo.size());
    for (std::string name : {"optimal", "cover", "lookahead", "band", "diagfirst", "random"}) {
        Result r = forward(name, mx);
        const char* n = name.c_str();
        std::printf("policy %s ev %.6f sd %.6f pfull %.6f\n", n, r.ev, std::sqrt(r.ev2 - r.ev * r.ev), r.pfull);
        std::printf("pline %s", n); for (double x : r.pline) std::printf(" %.6f", x); std::printf("\n");
        std::printf("sline %s", n); for (int l = 0; l < 8; ++l) std::printf(" %.4f", r.pline[l] > 0 ? r.sline[l] / r.pline[l] : 0); std::printf("\n");
        std::printf("filled %s", n); for (double x : r.nfilled) std::printf(" %.6f", x); std::printf("\n");
        std::printf("cellmean %s", n); for (int i = 0; i < 9; ++i) std::printf(" %.4f", r.cellp[i] > 0 ? r.cellv[i] / r.cellp[i] : 0); std::printf("\n");
        std::printf("cellp %s", n); for (double x : r.cellp) std::printf(" %.6f", x); std::printf("\n");
        for (int v = 1; v <= NV; ++v) { std::printf("where %s %d", n, v); for (int i = 0; i < 9; ++i) std::printf(" %.6f", r.where[v][i]); std::printf("\n"); }
        std::printf("hist %s", n); for (auto& [sc, p] : r.hist) std::printf(" %d:%.10f", sc, p); std::printf("\n");
    }
    std::printf("first"); for (int v = 1; v <= NV; ++v) std::printf(" %d:%d", v, mx.choose(0, v)); std::printf("\n");
}
