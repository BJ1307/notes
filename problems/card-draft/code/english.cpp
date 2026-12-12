// 英文版第 2 问：15 张数字牌（红、蓝、黄 × 1–5），开局前从 9 张奖励卡里选 3 张，5 轮每轮抽 3 留 1。
// 对每一种选法（C(9,3) = 84 种），用动态规划精确算出最优期望得分；再按最优策略模拟很多局得到分布。
//
// 用法：english all              每种选法一行：三张卡的编号 最优期望
//       english dist a b c 局数 种子  按选法 (a,b,c) 的最优策略玩，每局输出得分
//       english deck 策略 局数 种子     第 3 问：9 张奖励卡洗进牌堆（24 张、8 轮、留 8 张）
//                                       策略 greedy / roll / roll2 / roll3 / clair，每局输出得分
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// 牌 c = 0..14：颜色 c / 5（0 红 1 蓝 2 黄），数字 c % 5 + 1
int color(int c) { return c / 5; }
int num(int c) { return c % 5 + 1; }

// 9 张奖励卡
// 0 蓝 1–5 全有 +25；1 数字 1–5 各至少一张 +20；2 三张 4 全有 +10；3 只有一张 4 +10；
// 4 数字 2 的张数多于 4 +10；5 只有一张黄牌 +10；6 每张 1 +4；7 每张红牌 +3；8 每种颜色最小的数再算一次
int bonus(int b, int mask) {
    int cnt[6] = {0}, colcnt[3] = {0}, mn[3] = {9, 9, 9}, blue = 0;
    for (int c = 0; c < 15; ++c)
        if (mask >> c & 1) {
            cnt[num(c)]++; colcnt[color(c)]++;
            if (num(c) < mn[color(c)]) mn[color(c)] = num(c);
            if (color(c) == 1) blue |= 1 << (num(c) - 1);
        }
    switch (b) {
        case 0: return blue == 31 ? 25 : 0;
        case 1: return (cnt[1] && cnt[2] && cnt[3] && cnt[4] && cnt[5]) ? 20 : 0;
        case 2: return cnt[4] == 3 ? 10 : 0;
        case 3: return cnt[4] == 1 ? 10 : 0;
        case 4: return cnt[2] > cnt[4] ? 10 : 0;
        case 5: return colcnt[2] == 1 ? 10 : 0;
        case 6: return 4 * cnt[1];
        case 7: return 3 * colcnt[0];
        case 8: { int s = 0; for (int k = 0; k < 3; ++k) if (colcnt[k]) s += mn[k]; return s; }
        case 9: return 0;                       // 9 = 空白（用来算“只选两张”）
    }
    return 0;
}

std::vector<float> SCORE;                       // SCORE[mask] = 数字之和 + 选中的 3 张奖励卡
std::vector<std::unordered_map<uint32_t, float>> MEMO(4);

float value(int R, int K, int r) {              // 剩下的牌 R、留下的牌 K、已经玩了 r 轮：最优期望得分
    if (r == 4) {                               // 最后一轮：剩下的 3 张就是最后一次抽到的
        float best = -1;
        for (int c = 0; c < 15; ++c) if (R >> c & 1) best = std::max(best, SCORE[K | 1 << c]);
        return best;
    }
    uint32_t key = (uint32_t)R | (uint32_t)K << 15;
    auto it = MEMO[r].find(key);
    if (it != MEMO[r].end()) return it->second;
    int idx[15], n = 0;
    for (int c = 0; c < 15; ++c) if (R >> c & 1) idx[n++] = c;
    double tot = 0; int draws = 0;
    for (int a = 0; a < n; ++a)                 // 枚举这一轮抽到的 3 张
        for (int b = a + 1; b < n; ++b)
            for (int c = b + 1; c < n; ++c) {
                int tri[3] = {idx[a], idx[b], idx[c]};
                int R2 = R & ~(1 << tri[0]) & ~(1 << tri[1]) & ~(1 << tri[2]);
                float best = -1;
                for (int t : tri) best = std::max(best, value(R2, K | 1 << t, r + 1));
                tot += best; ++draws;
            }
    float v = (float)(tot / draws);
    MEMO[r][key] = v;
    return v;
}

void setup(int b1, int b2, int b3) {
    SCORE.assign(1 << 15, 0);
    for (int m = 0; m < (1 << 15); ++m) {
        if (__builtin_popcount(m) != 5) continue;
        int s = 0;
        for (int c = 0; c < 15; ++c) if (m >> c & 1) s += num(c);
        SCORE[m] = (float)(s + bonus(b1, m) + bonus(b2, m) + bonus(b3, m));
    }
    for (auto& m : MEMO) { m.clear(); m.reserve(1 << 20); }
}

// ---------- 第 3 问：奖励卡在牌堆里 ----------
// 牌 0..14 是数字牌，15..23 是奖励卡（第 b 张是 15 + b）。手里的奖励卡按手里的数字牌结算。
int score24(int K) {
    int nums = K & ((1 << 15) - 1), s = 0;
    for (int c = 0; c < 15; ++c) if (nums >> c & 1) s += num(c);
    for (int b = 0; b < 9; ++b) if (K >> (15 + b) & 1) s += bonus(b, nums);
    return s;
}

// 基础策略：留下让“现在的得分 + 奖励卡的预估价值”最大的牌。奖励卡的预估价值 THETA 粗略地给。
const double THETA[9] = {0, 8, 2, 4, 4, 3, 5, 6, 5};
double potential(int K) {
    double p = score24(K);
    for (int b = 0; b < 9; ++b) if (K >> (15 + b) & 1) p += THETA[b] * 0.5;
    return p;
}
int greedy_pick(int K, const int tri[3]) {
    int best = tri[0]; double bv = -1e9;
    for (int i = 0; i < 3; ++i) {
        double v = potential(K | 1 << tri[i]);
        if (v > bv) { bv = v; best = tri[i]; }
    }
    return best;
}

int play_from(int K, std::vector<int> rest, int depth, int sims, std::mt19937_64& rng);

// 前瞻：对 3 个选项，把剩下的牌随机排 sims 次，用（低一层的）策略打完，取平均最高的
int rollout_pick(int K, const int tri[3], const std::vector<int>& rest, int depth, int sims, std::mt19937_64& rng) {
    if (depth == 0) return greedy_pick(K, tri);
    double tot[3] = {0, 0, 0};
    std::vector<int> r2 = rest;
    for (int m = 0; m < sims; ++m) {
        std::shuffle(r2.begin(), r2.end(), rng);
        for (int i = 0; i < 3; ++i) tot[i] += play_from(K | 1 << tri[i], r2, depth - 1, 4, rng);
    }
    int b = 0;
    for (int i = 1; i < 3; ++i) if (tot[i] > tot[b]) b = i;
    return tri[b];
}

int play_from(int K, std::vector<int> rest, int depth, int sims, std::mt19937_64& rng) {
    for (size_t r = 0; r + 3 <= rest.size(); r += 3) {
        int tri[3] = {rest[r], rest[r + 1], rest[r + 2]};
        std::vector<int> later(rest.begin() + r + 3, rest.end());
        K |= 1 << rollout_pick(K, tri, later, depth, sims, rng);
    }
    return score24(K);
}

int clair(int K, const int* order, int r) {                     // 事先知道全部顺序时的最优（上界）
    if (r == 8) return score24(K);
    int best = 0;
    for (int i = 0; i < 3; ++i) best = std::max(best, clair(K | 1 << order[3 * r + i], order, r + 1));
    return best;
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "deck") {
        std::string pol = argv[2];
        int games = std::atoi(argv[3]);
        unsigned long long seed = std::strtoull(argv[4], nullptr, 10);
        std::mt19937_64 rng(seed + 1000003);
        for (int g = 0; g < games; ++g) {
            std::mt19937_64 grng(seed * 7919 + g);               // 同一局在不同策略下发同样的牌
            std::vector<int> deck(24);
            for (int i = 0; i < 24; ++i) deck[i] = i;
            std::shuffle(deck.begin(), deck.end(), grng);
            int sc;
            if (pol == "clair") sc = clair(0, deck.data(), 0);
            else sc = play_from(0, deck, pol == "greedy" ? 0 : pol == "roll" ? 1 : pol == "roll2" ? 2 : 3, pol == "roll" ? 48 : 12, rng);
            std::printf("%d\n", sc);
        }
        return 0;
    }
    if (mode == "all") {
        for (int a = 0; a < 9; ++a)
            for (int b = a + 1; b < 9; ++b)
                for (int c = b + 1; c < 9; ++c) {
                    setup(a, b, c);
                    std::printf("%d %d %d %.6f\n", a, b, c, value((1 << 15) - 1, 0, 0));
                    std::fflush(stdout);
                }
        return 0;
    }
    int a = std::atoi(argv[2]), b = std::atoi(argv[3]), c = std::atoi(argv[4]);
    int games = std::atoi(argv[5]);
    std::mt19937_64 rng(std::strtoull(argv[6], nullptr, 10));
    setup(a, b, c);
    std::printf("EV %.6f\n", value((1 << 15) - 1, 0, 0));
    for (int g = 0; g < games; ++g) {           // 按最优策略玩：每轮留下让 value 最大的那张
        int deck[15];
        for (int i = 0; i < 15; ++i) deck[i] = i;
        std::shuffle(deck, deck + 15, rng);
        int R = (1 << 15) - 1, K = 0;
        for (int r = 0; r < 5; ++r) {
            int tri[3] = {deck[3 * r], deck[3 * r + 1], deck[3 * r + 2]};
            int R2 = R & ~(1 << tri[0]) & ~(1 << tri[1]) & ~(1 << tri[2]);
            int pick = tri[0]; float best = -1;
            for (int t : tri) {
                float v = r == 4 ? SCORE[K | 1 << t] : value(R2, K | 1 << t, r + 1);
                if (v > best) { best = v; pick = t; }
            }
            K |= 1 << pick; R = R2;
        }
        std::printf("%.0f %d\n", SCORE[K], K);
    }
}
