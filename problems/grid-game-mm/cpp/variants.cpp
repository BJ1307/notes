// 3×3 递增格子游戏的各种变体：精确动态规划（最优玩法的期望），以及两块板共用一副牌的模拟。
// 用法：./variants 模式 [NV COPIES]
//   模式（可以用逗号组合）：
//     base       题目原规则：行从左到右、列从上到下严格递增（和同一行/列里所有已放的牌比），8 条线计分
//     count      收益改成“一共放了几张牌”
//     diaginc    主对角线（左上到右下）也要递增
//     antiinc    反对角线（左下到右上）也要递增
//     norepeat   两条对角线上不能有相同的牌（行和列本来就不会重复）
//     touch      只和相邻（上下左右挨着）的牌比大小
//     nodiag     对角线不计分（只有 3 行 3 列）
//     two        每次翻两张，挑一张放，另一张放回牌堆洗匀；两张都放不下才结束
//     twoonce    整局只有一次机会：某一次翻两张挑一张
//     dist       输出最优玩法下分数的精确分布
//     boards     两块板共用一副牌（每张牌放进任意一块板），模拟 SIMS 局
//     usage      （和 twoonce 一起用）最优玩法下，“翻两张”的机会在第几张牌时用掉
//     guardmain  前三张必须放在主对角线（左上、中心、右下）上：这条线一定填满，之后最优
//     guardanti  前三张必须放在反对角线（右上、中心、左下）上
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

static int NV = 10, COPIES = 4;
static bool COUNT = false, DIAGINC = false, ANTIINC = false, NOREPEAT = false, TOUCH = false, NODIAG = false;
static bool TWO = false, TWOONCE = false, GUARDMAIN = false, GUARDANTI = false;
using State = uint64_t;                                   // 每格 4 位：0 = 空；第 40 位 = “翻两张”的机会还在
inline int get(State s, int i) { return int((s >> (4 * i)) & 15); }
inline State put(State s, int i, int v) { return s | (State(v) << (4 * i)); }
static const State OPT = State(1) << 40;
static const int LINES[8][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6}, {1, 4, 7}, {2, 5, 8}, {0, 4, 8}, {2, 4, 6}};

int placed(State s) { int k = 0; for (int i = 0; i < 9; ++i) k += get(s, i) > 0; return k; }

int score(State s) {
    if (COUNT) return placed(s);
    int tot = 0;
    for (int l = 0; l < (NODIAG ? 6 : 8); ++l) {
        int a = get(s, LINES[l][0]), b = get(s, LINES[l][1]), c = get(s, LINES[l][2]);
        if (a && b && c) tot += a + b + c;
    }
    return tot;
}

// 一条线上按顺序递增：已放的牌之间，前面的比后面的小
bool inc_ok(State s, const int* cells, int n, int pos, int v) {
    for (int j = 0; j < n; ++j) {
        if (j == pos) continue;
        int w = get(s, cells[j]);
        if (!w) continue;
        bool adjacent = std::abs(j - pos) == 1;
        if (TOUCH && !adjacent) continue;
        if (j < pos && w >= v) return false;
        if (j > pos && w <= v) return false;
    }
    return true;
}

bool legal(State s, int cell, int v) {
    if (get(s, cell)) return false;
    if ((GUARDMAIN || GUARDANTI) && placed(s & ~OPT) < 3) {             // 前三张只能放在指定的对角线上
        bool on = GUARDMAIN ? (cell == 0 || cell == 4 || cell == 8) : (cell == 2 || cell == 4 || cell == 6);
        if (!on) return false;
    }
    int r = cell / 3, c = cell % 3;
    int row[3] = {r * 3, r * 3 + 1, r * 3 + 2}, col[3] = {c, c + 3, c + 6};
    if (!inc_ok(s, row, 3, c, v) || !inc_ok(s, col, 3, r, v)) return false;
    static const int D[3] = {0, 4, 8}, A[3] = {6, 4, 2};   // 主对角线左上到右下；反对角线左下到右上
    for (int k = 0; k < 3; ++k) {
        if (DIAGINC && D[k] == cell && !inc_ok(s, D, 3, k, v)) return false;
        if (ANTIINC && A[k] == cell && !inc_ok(s, A, 3, k, v)) return false;
        if (NOREPEAT) {
            if (D[k] == cell) for (int j = 0; j < 3; ++j) if (get(s, D[j]) == v) return false;
            if (A[k] == cell) for (int j = 0; j < 3; ++j) if (get(s, A[j]) == v) return false;
        }
    }
    return true;
}

void counts(State s, int* cnt, int& left) {
    for (int v = 0; v <= NV; ++v) cnt[v] = COPIES;
    int k = 0;
    for (int i = 0; i < 9; ++i) if (get(s, i)) { cnt[get(s, i)]--; k++; }
    left = NV * COPIES - k;
}

std::unordered_map<State, double> memo;

double V(State s);

double best_place(State s, int v, bool& any) {             // 把 v 放进最好的格子；any = 有没有地方放
    double best = 0; any = false;
    for (int i = 0; i < 9; ++i)
        if (legal(s, i, v)) { double x = V(put(s, i, v)); if (!any || x > best) { best = x; any = true; } }
    return best;
}

double one_card(State s) {                                 // 翻一张
    int cnt[16], left; counts(s, cnt, left);
    double res = 0;
    for (int v = 1; v <= NV; ++v) {
        if (cnt[v] <= 0) continue;
        bool any; double b = best_place(s, v, any);
        res += double(cnt[v]) / left * (any ? b : score(s & ~OPT));
    }
    return res;
}

double two_cards(State s) {                                // 翻两张（不放回地抽），挑一张放，另一张放回
    int cnt[16], left; counts(s, cnt, left);
    if (left < 2) return one_card(s);
    double res = 0;
    for (int a = 1; a <= NV; ++a) {
        if (cnt[a] <= 0) continue;
        for (int b = 1; b <= NV; ++b) {
            int cb = cnt[b] - (a == b);
            if (cb <= 0) continue;
            double p = double(cnt[a]) / left * cb / (left - 1);
            bool x1, x2; double v1 = best_place(s, a, x1), v2 = best_place(s, b, x2);
            double v = x1 && x2 ? std::max(v1, v2) : x1 ? v1 : x2 ? v2 : score(s & ~OPT);
            res += p * v;
        }
    }
    return res;
}

double V(State s) {
    auto it = memo.find(s);
    if (it != memo.end()) return it->second;
    double res;
    if (placed(s) == 9) res = score(s & ~OPT);
    else if (TWO) res = two_cards(s);
    else if (TWOONCE && (s & OPT)) res = std::max(one_card(s), two_cards(s & ~OPT));
    else res = one_card(s);
    return memo[s] = res;
}

int choose(State s, int v) {
    int arg = -1; double best = 0;
    for (int i = 0; i < 9; ++i) if (legal(s, i, v)) { double x = V(put(s, i, v)); if (arg < 0 || x > best) { best = x; arg = i; } }
    return arg;
}

void distribution() {                                     // 只对“翻一张”的规则：最优玩法下分数的精确分布
    std::map<State, double> layer{{0, 1.0}};
    std::map<int, double> hist;
    double cellp[9] = {0}, cellv[9] = {0};
    auto stats = [&](State s, double p) { for (int i = 0; i < 9; ++i) if (get(s, i)) { cellp[i] += p; cellv[i] += p * get(s, i); } };
    for (int k = 0; k <= 9; ++k) {
        std::map<State, double> next;
        for (auto& [s, p] : layer) {
            if (k == 9) { hist[score(s)] += p; stats(s, p); continue; }
            int cnt[16], left; counts(s, cnt, left);
            for (int v = 1; v <= NV; ++v) {
                if (cnt[v] <= 0) continue;
                double q = p * cnt[v] / left;
                int i = choose(s, v);
                if (i < 0) { hist[score(s)] += q; stats(s, q); } else next[put(s, i, v)] += q;
            }
        }
        layer.swap(next);
    }
    std::printf("hist");
    for (auto& [sc, p] : hist) std::printf(" %d:%.10f", sc, p);
    std::printf("\ncellmean");
    for (int i = 0; i < 9; ++i) std::printf(" %.4f", cellp[i] > 0 ? cellv[i] / cellp[i] : 0);
    std::printf("\ncellp");
    for (int i = 0; i < 9; ++i) std::printf(" %.6f", cellp[i]);
    std::printf("\n");
}

void boards(int sims) {                                    // 两块板共用一副牌：每张牌放到让 V(A) + V(B) 最大的地方
    std::mt19937_64 rng(2026);
    double sum = 0, sum2 = 0, cards = 0, both_full = 0;
    std::vector<int> deck;
    for (int v = 1; v <= NV; ++v) for (int c = 0; c < COPIES; ++c) deck.push_back(v);
    for (int g = 0; g < sims; ++g) {
        std::shuffle(deck.begin(), deck.end(), rng);
        State A = 0, B = 0;
        int n = 0;
        for (int v : deck) {
            double best = -1; int which = -1, cell = -1;
            for (int b = 0; b < 2; ++b) {
                State me = b ? B : A, other = b ? A : B;
                for (int i = 0; i < 9; ++i)
                    if (legal(me, i, v)) {
                        double x = V(put(me, i, v)) + V(other);
                        if (x > best) { best = x; which = b; cell = i; }
                    }
            }
            if (which < 0) break;
            if (which) B = put(B, cell, v); else A = put(A, cell, v);
            n++;
            if (placed(A) == 9 && placed(B) == 9) break;
        }
        double sc = score(A) + score(B);
        sum += sc; sum2 += sc * sc; cards += n; both_full += placed(A) == 9 && placed(B) == 9;
    }
    double m = sum / sims;
    std::printf("boards_ev %.4f\nboards_sd %.4f\nboards_cards %.4f\nboards_bothfull %.4f\n", m, std::sqrt(sum2 / sims - m * m), cards / sims, both_full / sims);
}


void usage() {                                             // twoonce：机会在放了 k 张以后的那一步用掉的概率
    std::map<State, double> layer{{OPT, 1.0}};
    double used[10] = {0}, never = 0;
    for (int k = 0; k <= 9; ++k) {
        std::map<State, double> next;
        for (auto& [s, p] : layer) {
            if (k == 9) { if (s & OPT) never += p; continue; }
            int cnt[16], left; counts(s, cnt, left);
            bool use = (s & OPT) && left >= 2 && two_cards(s & ~OPT) > one_card(s);
            if (use) {
                used[k] += p;
                State t = s & ~OPT;
                for (int a = 1; a <= NV; ++a) {
                    if (cnt[a] <= 0) continue;
                    for (int b = 1; b <= NV; ++b) {
                        int cb = cnt[b] - (a == b);
                        if (cb <= 0) continue;
                        double q = p * double(cnt[a]) / left * cb / (left - 1);
                        int ia = choose(t, a), ib = choose(t, b);
                        double va = ia >= 0 ? V(put(t, ia, a)) : -1, vb = ib >= 0 ? V(put(t, ib, b)) : -1;
                        if (ia < 0 && ib < 0) continue;            // 两张都放不下：结束
                        next[va >= vb ? put(t, ia, a) : put(t, ib, b)] += q;
                    }
                }
            } else {
                for (int v = 1; v <= NV; ++v) {
                    if (cnt[v] <= 0) continue;
                    int i = choose(s, v);
                    if (i < 0) { if (s & OPT) never += p * cnt[v] / left; continue; }
                    next[put(s, i, v)] += p * cnt[v] / left;
                }
            }
        }
        layer.swap(next);
    }
    std::printf("usage");
    for (int k = 0; k < 9; ++k) std::printf(" %.6f", used[k]);
    std::printf("\nnever %.6f\n", never);
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "base";
    if (argc > 3) { NV = std::atoi(argv[2]); COPIES = std::atoi(argv[3]); }
    auto has = [&](const char* w) { return mode.find(w) != std::string::npos; };
    COUNT = has("count"); DIAGINC = has("diaginc"); ANTIINC = has("antiinc"); NOREPEAT = has("norepeat");
    TOUCH = has("touch"); NODIAG = has("nodiag"); TWOONCE = has("twoonce"); TWO = has("two") && !TWOONCE;
    GUARDMAIN = has("guardmain"); GUARDANTI = has("guardanti");
    State start = TWOONCE ? OPT : 0;
    double ev = V(start);
    std::printf("mode %s\nev %.6f\nstates %zu\n", mode.c_str(), ev, memo.size());
    if (TWOONCE) std::printf("ev_without %.6f\n", V(0));
    if (has("dist")) distribution();
    if (has("usage")) usage();
    if (has("boards")) boards(argc > 4 ? std::atoi(argv[4]) : 200000);
    return 0;
}
