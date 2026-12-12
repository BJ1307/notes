// 抽 3 留 1 的技能卡版本：24 张牌（15 张数字牌 + 9 张技能卡），8 轮，每轮抽 3 张留 1 张。
// 牌的编号：0–14 是数字牌，颜色 = id / 5（0 红、1 蓝、2 绿），数字 = id % 5 + 1；15–23 是技能卡。
// 用法：./cards 模式 局数 种子 [前瞻次数] [当作空白的技能掩码]
//   模式 heur：启发式策略；roll：启发式 + 蒙特卡洛前瞻；clair：事先知道全部顺序的最优（上界）
// 输出：每局一行“得分 留下的牌（24 位掩码）”。
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

enum Skill { BLUE5 = 15, ALL5, RED4, MINX2, NO4, TWO_GT_FOUR, EXTRA, UNK_A, UNK_B };
static uint32_t BLANK = 0;  // 被当成空白（没有效果）的技能卡

static bool has(uint32_t h, int c) { return (h >> c) & 1u; }
static bool live(uint32_t h, int s) { return has(h, s) && !has(BLANK, s); }

// 一手牌的最终得分
static int score(uint32_t h) {
    int sum = 0, red = 0, c2 = 0, c4 = 0, present = 0, blue = 0;
    int mn[3] = {9, 9, 9};
    for (int c = 0; c < 15; ++c)
        if (has(h, c)) {
            int col = c / 5, n = c % 5 + 1;
            sum += n;
            red += col == 0;
            c2 += n == 2;
            c4 += n == 4;
            present |= 1 << (n - 1);
            if (col == 1) blue |= 1 << (n - 1);
            mn[col] = std::min(mn[col], n);
        }
    int s = sum;
    if (live(h, BLUE5) && blue == 31) s += 25;
    if (live(h, ALL5) && present == 31) s += 20;
    if (live(h, RED4)) s += 4 * red;
    if (live(h, MINX2))
        for (int col = 0; col < 3; ++col)
            if (mn[col] < 9) s += mn[col];
    if (live(h, NO4) && c4 == 0) s += 10;
    if (live(h, TWO_GT_FOUR) && c2 > c4) s += 10;
    return s;
}

// ---------- 启发式：现在的得分 + 对未来技能收益的粗略估计 ----------
struct Theta { double all = 0.61, blue = 0.38, red = 0.61, minx = 2.1, two = 0.61, extra = 4.6; };  // 用交叉熵搜索调过
static Theta TH;

// h：手牌；deck：还没抽的牌；R：还剩几轮；extra：有没有没用掉的“取两张”
static double potential(uint32_t h, uint32_t deck, int R, bool extra) {
    double v = score(h);
    int slots = R + (extra ? 1 : 0);
    if (extra && R > 0) v += TH.extra;
    if (R == 0) return v;
    int present = 0, blue = 0, red_left = 0, c2 = 0, c4 = 0, two_left = 0, col_seen = 0, col_left = 0;
    for (int c = 0; c < 15; ++c) {
        int n = c % 5 + 1;
        if (has(h, c)) {
            present |= 1 << (n - 1); col_seen |= 1 << (c / 5);
            if (c / 5 == 1) blue |= 1 << (n - 1);
            c2 += n == 2; c4 += n == 4;
        }
        if (has(deck, c)) { red_left += c / 5 == 0; two_left += n == 2; col_left |= 1 << (c / 5); }
    }
    if (live(h, ALL5) && present != 31) {
        int miss = 0; bool ok = true;
        for (int n = 1; n <= 5; ++n)
            if (!(present >> (n - 1) & 1)) {
                ++miss;
                bool any = has(deck, n - 1) || has(deck, 5 + n - 1) || has(deck, 10 + n - 1);
                ok = ok && any;
            }
        if (ok && miss <= slots) { double p = 1; for (int i = 0; i < miss; ++i) p *= TH.all; v += 20 * p; }
    }
    if (live(h, BLUE5) && blue != 31) {
        int miss = 0; bool ok = true;
        for (int n = 1; n <= 5; ++n)
            if (!(blue >> (n - 1) & 1)) { ++miss; ok = ok && has(deck, 5 + n - 1); }
        if (ok && miss <= slots) { double p = 1; for (int i = 0; i < miss; ++i) p *= TH.blue; v += 25 * p; }
    }
    if (live(h, RED4)) v += 4 * TH.red * std::min(R, red_left);
    if (live(h, MINX2)) v += TH.minx * __builtin_popcount(col_left & ~col_seen & 7) * (R > 0);
    if (live(h, TWO_GT_FOUR) && c2 <= c4 && two_left > 0) {
        int need = c4 - c2 + 1;
        if (need <= std::min(two_left, slots)) { double p = 1; for (int i = 0; i < need; ++i) p *= TH.two; v += 10 * p; }
    }
    return v;
}

struct State { uint32_t hand = 0, deck = 0; bool extra = false; };

// 一轮的所有选择：留 1 张（3 种），或者用掉“取两张”留 2 张（3 种）
static int options(const State& s, const int* tri, int R, State* out) {
    int k = 0;
    for (int i = 0; i < 3; ++i) {
        State t = s;
        t.deck &= ~((1u << tri[0]) | (1u << tri[1]) | (1u << tri[2]));
        t.hand |= 1u << tri[i];
        if (tri[i] == EXTRA && !has(BLANK, EXTRA)) t.extra = true;   // 拿到“取两张”，以后的轮次才能用
        out[k++] = t;
    }
    if (s.extra)
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 3; ++j) {
                State t = s;
                t.deck &= ~((1u << tri[0]) | (1u << tri[1]) | (1u << tri[2]));
                t.hand |= (1u << tri[i]) | (1u << tri[j]);
                t.extra = false;
                out[k++] = t;
            }
    (void)R;
    return k;
}

static int heur_pick(const State& s, const int* tri, int R) {
    State opt[6];
    int k = options(s, tri, R, opt), best = 0;
    double bv = -1e9;
    for (int i = 0; i < k; ++i) {
        double v = potential(opt[i].hand, opt[i].deck, R - 1, opt[i].extra);
        if (v > bv) { bv = v; best = i; }
    }
    return best;
}

// 从状态 s、第 r 轮开始，用启发式把剩下的牌（顺序是 order）打完
static int finish(State s, const int* order, int r) {
    State opt[6];
    for (; r < 8; ++r) {
        const int* tri = order + 3 * r;
        int k = options(s, tri, 8 - r, opt);
        (void)k;
        s = opt[heur_pick(s, tri, 8 - r)];
    }
    return score(s.hand);
}

// 一层前瞻：在第 r 轮的状态 s，用剩余牌随机排 K 次估计每个选项，选平均分最高的（不偷看真实顺序）
static int rollout_pick(const State& s, const int* tri, int r, int K, std::mt19937_64& rng, int depth);

// 从第 r 轮开始按前瞻策略打完（真实顺序 order 只用来发牌，不用来决策）
static int play_rollout(State s, const int* order, int r, int K, std::mt19937_64& rng, int depth) {
    State opt[6];
    for (; r < 8; ++r) {
        const int* tri = order + 3 * r;
        int k = options(s, tri, 8 - r, opt);
        (void)k;
        int pick = (r == 7) ? heur_pick(s, tri, 8 - r) : rollout_pick(s, tri, r, K, rng, depth);
        s = opt[pick];
    }
    return score(s.hand);
}

static int rollout_pick(const State& s, const int* tri, int r, int K, std::mt19937_64& rng, int depth) {
    State opt[6];
    int k = options(s, tri, 8 - r, opt);
    std::vector<int> rest;
    for (int c = 0; c < 24; ++c)
        if (has(opt[0].deck, c)) rest.push_back(c);
    std::vector<double> tot(k, 0.0);
    std::array<int, 24> o2{};
    for (int rep = 0; rep < K; ++rep) {
        std::shuffle(rest.begin(), rest.end(), rng);
        for (size_t i = 0; i < rest.size(); ++i) o2[3 * (r + 1) + i] = rest[i];
        for (int i = 0; i < k; ++i)
            tot[i] += depth <= 1 ? finish(opt[i], o2.data(), r + 1) : play_rollout(opt[i], o2.data(), r + 1, 6, rng, depth - 1);
    }
    return int(std::max_element(tot.begin(), tot.end()) - tot.begin());
}

// 事先知道全部顺序时的最优（深度优先搜索）
static int clair(State s, const int* order, int r) {
    if (r == 8) return score(s.hand);
    State opt[6];
    int k = options(s, order + 3 * r, 8 - r, opt), best = -1;
    for (int i = 0; i < k; ++i) best = std::max(best, clair(opt[i], order, r + 1));
    return best;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "用法：%s heur|roll|clair 局数 种子 [前瞻次数] [空白掩码]\n", argv[0]); return 1; }
    std::string mode = argv[1];
    int games = std::atoi(argv[2]);
    uint64_t seed = std::strtoull(argv[3], nullptr, 10);
    std::mt19937_64 grng(seed), rng(seed + 1000003);   // 发牌和前瞻用两个独立的随机数流：不同策略可以在同样的牌局上比
    int K = argc > 4 ? std::atoi(argv[4]) : 48;
    BLANK = argc > 5 ? uint32_t(std::strtoul(argv[5], nullptr, 10)) : 0u;
    BLANK |= (1u << UNK_A) | (1u << UNK_B);   // 两张没记录的技能卡当作空白
    if (argc > 11) {                           // 可选：启发式的 6 个参数
        TH.all = std::atof(argv[6]); TH.blue = std::atof(argv[7]); TH.red = std::atof(argv[8]);
        TH.minx = std::atof(argv[9]); TH.two = std::atof(argv[10]); TH.extra = std::atof(argv[11]);
    }
    std::array<int, 24> order;
    for (int g = 0; g < games; ++g) {
        for (int i = 0; i < 24; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), grng);
        State s;
        s.deck = (1u << 24) - 1;
        int sc;
        if (mode == "clair") {
            sc = clair(s, order.data(), 0);
            std::printf("%d 0\n", sc);
            continue;
        }
        for (int r = 0; r < 8; ++r) {
            const int* tri = order.data() + 3 * r;
            State opt[6];
            int k = options(s, tri, 8 - r, opt), pick = 0;
            if (mode == "heur" || r == 7) {
                pick = heur_pick(s, tri, 8 - r);
            } else if (mode == "roll2" || mode == "roll3") {
                pick = rollout_pick(s, tri, r, K, rng, mode == "roll2" ? 2 : 3);   // 多层前瞻：模拟里的后续决策也用前瞻（每次 6 个排列）
            } else {
                // 前瞻：剩下的牌随机排 K 次（各选项用同一批排列），每个选项用启发式打完，取平均分最高的
                std::vector<int> rest;
                for (int c = 0; c < 24; ++c)
                    if (has(opt[0].deck, c)) rest.push_back(c);
                std::vector<double> tot(k, 0.0);
                std::array<int, 24> o2 = order;
                for (int rep = 0; rep < K; ++rep) {
                    std::shuffle(rest.begin(), rest.end(), rng);
                    for (size_t i = 0; i < rest.size(); ++i) o2[3 * (r + 1) + i] = rest[i];
                    for (int i = 0; i < k; ++i) tot[i] += finish(opt[i], o2.data(), r + 1);
                }
                pick = int(std::max_element(tot.begin(), tot.end()) - tot.begin());
            }
            s = opt[pick];
            if (std::getenv("TRACE"))   // 打印过程：轮次、抽到的 3 张、这一轮之后的手牌
                std::fprintf(stderr, "%d %d %d %d %u\n", r + 1, tri[0], tri[1], tri[2], s.hand);
        }
        sc = score(s.hand);
        std::printf("%d %u\n", sc, s.hand);
    }
    return 0;
}
