// 四张牌的五个合约：给定已经翻开的牌，枚举剩下的牌里抽剩下几张的全部组合，算每个合约的期望和标准差。
// 用法：cardmm [已翻开的牌 ...]，牌写成 点数 + 花色字母，例如 8d 3c 10h（s 黑桃 h 红桃 d 方块 c 梅花，A 写 1）
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Card { int v; char s; };
bool red(const Card& c) { return c.s == 'h' || c.s == 'd'; }

void payoff(const Card* h, double* x) {                    // 五个合约在一手 4 张牌上的支付
    int sum = 0, rsum = 0, nd = 0, nr = 0, mc = 99;
    for (int i = 0; i < 4; ++i) {
        sum += h[i].v;
        if (red(h[i])) { rsum += h[i].v; ++nr; }
        if (h[i].s == 'd') ++nd;
        if (h[i].s == 'c' && h[i].v < mc) mc = h[i].v;
    }
    x[0] = sum; x[1] = rsum; x[2] = nd ? 24.0 / nd : 0.0; x[3] = mc == 99 ? 0 : mc; x[4] = std::pow(5.0, nr);
}

int main(int argc, char** argv) {
    std::vector<Card> known, rest;
    for (int i = 1; i < argc; ++i) {
        int n = std::strlen(argv[i]);
        known.push_back({std::atoi(std::string(argv[i], n - 1).c_str()), argv[i][n - 1]});
    }
    const char* suits = "shdc";
    for (int s = 0; s < 4; ++s)
        for (int v = 1; v <= 10; ++v) {
            bool used = false;
            for (auto& k : known) used |= (k.v == v && k.s == suits[s]);
            if (!used) rest.push_back({v, suits[s]});
        }
    int need = 4 - (int)known.size(), m = rest.size();
    double s1[5] = {0}, s2[5] = {0};
    long cnt = 0;
    std::vector<int> idx(need);
    for (int i = 0; i < need; ++i) idx[i] = i;
    while (true) {                                          // 依次枚举 need 张的所有组合
        Card h[4];
        for (size_t i = 0; i < known.size(); ++i) h[i] = known[i];
        for (int i = 0; i < need; ++i) h[known.size() + i] = rest[idx[i]];
        double x[5];
        payoff(h, x);
        for (int k = 0; k < 5; ++k) { s1[k] += x[k]; s2[k] += x[k] * x[k]; }
        ++cnt;
        int i = need - 1;
        while (i >= 0 && idx[i] == m - need + i) --i;
        if (i < 0) break;
        ++idx[i];
        for (int j = i + 1; j < need; ++j) idx[j] = idx[j - 1] + 1;
        if (need == 0) break;
    }
    const char* nm[5] = {"X1", "X2", "X3", "X4", "X5"};
    for (int k = 0; k < 5; ++k) {
        double mu = s1[k] / cnt;
        std::printf("%s %.4f %.4f\n", nm[k], mu, std::sqrt(s2[k] / cnt - mu * mu));
    }
}
