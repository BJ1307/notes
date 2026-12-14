// 第 330 题：用 C++ 重放一局局的游戏，核对策略的公平价值（和 Python 的 play 同一个策略）。
// 用法：cs_gridprod 局数
#include <algorithm>
#include <cmath>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using Line = std::array<int, 3>;
const Line LINES[6] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6}, {1, 4, 7}, {2, 5, 8}};

bool in(const Line& L, int p) { return std::find(L.begin(), L.end(), p) != L.end(); }

// 面试官的交换：线里最大的 ↔ 线外最小的（线外更小才换）；返回是否交换，以及两个位置
bool do_swap(std::array<int, 9>& g, const Line& L, int& i, int& j) {
    i = L[0];
    for (int p : L) if (g[p] > g[i]) i = p;
    j = -1;
    for (int p = 0; p < 9; ++p) if (!in(L, p) && (j < 0 || g[p] < g[j])) j = p;
    if (g[j] < g[i]) { std::swap(g[i], g[j]); return true; }
    return false;
}

// 已翻开的牌跟着交换移动
void move(std::map<int, int>& known, int i, int j) {
    auto a = known.find(i); auto b = known.find(j);
    bool hi = a != known.end(), hj = b != known.end();
    int vi = hi ? a->second : 0, vj = hj ? b->second : 0;
    known.erase(i); known.erase(j);
    if (hi) known[j] = vi;
    if (hj) known[i] = vj;
}

int main(int argc, char** argv) {
    long T = argc > 1 ? std::atol(argv[1]) : 100000;
    std::mt19937_64 rng(3);
    std::vector<int> deck(13);
    double sum = 0, sum2 = 0;
    std::vector<int> all;
    for (long t = 0; t < T; ++t) {
        std::iota(deck.begin(), deck.end(), 1);
        std::shuffle(deck.begin(), deck.end(), rng);
        std::array<int, 9> g;
        std::copy(deck.begin(), deck.begin() + 9, g.begin());
        std::map<int, int> known{{4, g[4]}, {0, g[0]}};       // 中间牌 + 第 1 轮翻位置 0
        std::set<int> big, small;
        Line L1 = {0, 1, 2};
        int i1 = -1, j1 = -1, i, j;
        if (do_swap(g, L1, i, j)) { move(known, i, j); i1 = i; j1 = j; big.insert(j); small.insert(i); }
        Line L2 = LINES[0];
        bool ok = false;
        if (i1 >= 0) { Line col = {i1 % 3, i1 % 3 + 3, i1 % 3 + 6}; if (!in(col, j1)) { L2 = col; ok = true; } }
        if (!ok) for (int k = 5; k >= 0; --k)                  // 否则：最后一条不含 j1、也不是第 1 轮那条的线
            if ((j1 < 0 || !in(LINES[k], j1)) && LINES[k] != L1) { L2 = LINES[k]; break; }
        int flip = -1;
        for (int p : L2) if (!known.count(p) && !small.count(p)) { flip = p; break; }
        if (flip < 0) for (int p : L2) if (!known.count(p)) { flip = p; break; }
        if (flip >= 0) known[flip] = g[flip];
        if (do_swap(g, L2, i, j)) { move(known, i, j); big.erase(i); small.erase(j); big.insert(j); small.insert(i); }
        double ks = 0; for (auto& kv : known) ks += kv.second;
        double um = (91 - ks) / (13 - (double)known.size());   // 没翻开的牌的平均
        double bestv = -1; int bestk = 0;
        for (int k = 0; k < 6; ++k) {
            double e = 1;
            for (int p : LINES[k]) {
                if (known.count(p)) e *= known[p];
                else if (big.count(p)) e *= std::max(10.5, um);
                else if (small.count(p)) e *= 2.0;
                else e *= um;
            }
            if (e > bestv) { bestv = e; bestk = k; }
        }
        int prod = 1; for (int p : LINES[bestk]) prod *= g[p];
        sum += prod; sum2 += double(prod) * prod; all.push_back(prod);
    }
    std::sort(all.begin(), all.end());
    double m = sum / T;
    std::printf("局数 %ld  平均得分 %.1f  标准差 %.1f  2.5%% 分位 %d  97.5%% 分位 %d\n", T, m,
                std::sqrt(sum2 / T - m * m), all[size_t(0.025 * T)], all[size_t(0.975 * T)]);
}
