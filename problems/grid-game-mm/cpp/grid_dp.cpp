// 3×3 递增格子游戏：把几种“人能执行的摆法”各自精确算一遍，用来核对纸笔估算。
// 牌堆 1..NV 每个 COPIES 张（题目是 10 和 4）。每抽一张牌必须放进一个合法的空格：
// 同一行左边已放的牌比它小、右边的比它大，同一列上面的小、下面的大。放不下就结束。
// 计分：3 行、3 列、2 条对角线，填满的线得到三个数之和。
// 做法：从空格子开始，按“已经放了几张”一层一层把概率往前推（每种局面记一个概率），结束时记到最终分数上。
// 编译：g++ -O2 -std=c++17 grid_dp.cpp -o grid_dp      运行：./grid_dp [NV COPIES]
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

static int NV = 10, COPIES = 4;
static const int NC = 9;                                   // 格子按行编号 0..8
using State = uint64_t;                                    // 每格 4 位：0 = 空，1..10 = 牌面

inline int get(State s, int i) { return int((s >> (4 * i)) & 15); }
inline State put(State s, int i, int v) { return s | (State(v) << (4 * i)); }

static const int LINES[8][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8},      // 三行
                                {0, 3, 6}, {1, 4, 7}, {2, 5, 8},      // 三列
                                {0, 4, 8}, {2, 4, 6}};                // 主对角线、反对角线

int full_lines(State s) {
    int n = 0;
    for (auto& L : LINES) n += get(s, L[0]) && get(s, L[1]) && get(s, L[2]);
    return n;
}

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

// ---------- 几种人能执行的摆法 ----------
static const double BAND[5] = {1.5, 3.0, 5.5, 8.0, 9.5};   // 笔记里的 5 条斜带：1-2、2-4、4-7、7-9、9-10 的中点
static const double ZONE[5] = {1.0, 3.0, 5.5, 8.0, 10.0};  // 纸笔规则的自然区：左上只给 1、右下只给 10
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

double coverage(State s) {                                 // 剩下的牌：有地方放算 1 张，有两个以上地方放再算半张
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

Moves policy(const std::string& n, State s, int v) {
    std::vector<int> L;
    for (int i = 0; i < NC; ++i) if (legal(s, i, v)) L.push_back(i);
    if (L.empty()) return {};
    auto pick = [&](auto key) { int a = L[0]; for (int i : L) if (key(i) < key(a) - 1e-12) a = i; return Moves{{a, 1.0}}; };
    if (n == "random") { Moves m; for (int i : L) m.push_back({i, 1.0 / L.size()}); return m; }
    if (n == "diagfirst")                                  // 先占对角线（四角 + 中心），对角线放不下才放边上；同类里按斜带
        return pick([&](int i) { return (i % 2 ? 100 : 0) + gap(BAND, i, v); });
    if (n == "band") return pick([&](int i) { return gap(BAND, i, v); });
    if (n == "lookahead")                                  // 下一张最容易放下；一样就按斜带
        return pick([&](int i) { return -survive_next(put(s, i, v)) * 1000 + gap(BAND, i, v); });
    if (n == "paper")                                      // 纸笔规则：覆盖 − 3 × 离自然区的距离 + 0.3 × 马上得的分
        return pick([&](int i) { State t = put(s, i, v); return -coverage(t) + 3 * gap(ZONE, i, v) - 0.3 * score(t); });
    std::fprintf(stderr, "unknown policy %s\n", n.c_str()); std::exit(1);
}

struct Result {
    double ev = 0, ev2 = 0;
    std::map<int, double> hist;                            // 分数分布
    std::array<double, 8> pline{}, sline{};                // 每条线填满的概率；填满时三个数之和 × 概率
    std::array<double, 10> endp{}, endlines{}, endscore{}; // 结束时放了 k 张的概率；那时填满几条线、几分（× 概率）
    std::array<double, 9> cellp{};                         // 每格最后被填上的概率
};

Result forward(const std::string& name) {
    Result R;
    std::map<State, double> layer{{0, 1.0}};
    auto finish = [&](State s, double p) {
        int sc = score(s), k = 0, nl = full_lines(s);
        for (int i = 0; i < NC; ++i) if (get(s, i)) { k++; R.cellp[i] += p; }
        R.hist[sc] += p; R.ev += p * sc; R.ev2 += p * sc * sc;
        R.endp[k] += p; R.endlines[k] += p * nl; R.endscore[k] += p * sc;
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
                double q = p * c / left;                   // 下一张是 v 的概率
                Moves m = policy(name, s, v);
                if (m.empty()) finish(s, q);               // 放不下：结束
                else for (auto& [i, w] : m) next[put(s, i, v)] += q * w;
            }
        }
        layer.swap(next);
    }
    return R;
}

int main(int argc, char** argv) {
    if (argc >= 3) { NV = std::atoi(argv[1]); COPIES = std::atoi(argv[2]); }
    std::printf("NV %d COPIES %d\n", NV, COPIES);
    for (std::string name : {"paper", "lookahead", "band", "diagfirst", "random"}) {
        Result r = forward(name);
        const char* n = name.c_str();
        std::printf("policy %s ev %.6f sd %.6f\n", n, r.ev, std::sqrt(r.ev2 - r.ev * r.ev));
        std::printf("pline %s", n); for (double x : r.pline) std::printf(" %.6f", x); std::printf("\n");
        std::printf("sline %s", n); for (int l = 0; l < 8; ++l) std::printf(" %.4f", r.pline[l] > 0 ? r.sline[l] / r.pline[l] : 0); std::printf("\n");
        std::printf("endp %s", n); for (double x : r.endp) std::printf(" %.6f", x); std::printf("\n");
        std::printf("endlines %s", n); for (int k = 0; k <= NC; ++k) std::printf(" %.4f", r.endp[k] > 0 ? r.endlines[k] / r.endp[k] : 0); std::printf("\n");
        std::printf("endscore %s", n); for (int k = 0; k <= NC; ++k) std::printf(" %.4f", r.endp[k] > 0 ? r.endscore[k] / r.endp[k] : 0); std::printf("\n");
        std::printf("cellp %s", n); for (double x : r.cellp) std::printf(" %.6f", x); std::printf("\n");
        std::printf("hist %s", n); for (auto& [sc, p] : r.hist) std::printf(" %d:%.10f", sc, p); std::printf("\n");
    }
}
