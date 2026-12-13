// 五人抢 1 号位：所有人都在 k 号位 claim 时每人的长期平均，以及一个人单独偏离（32 种策略）能拿到的最好平均。
// 输出每行：k 大家的平均 最好偏离的平均（取对玩家 0 最差的起点）
#include <cstdio>
#include <vector>
#include <algorithm>

const int N = 5, PAY[6] = {0, 10, 9, 8, 7, 6};

// strat[p]：玩家 p 会 claim 的号位（位掩码，第 k 位 = k 号位）。返回玩家 0 从 first 开始的长期平均
double longRun(const int strat[N], int first) {
    int seenAt[N]; std::fill(seenAt, seenAt + N, -1);
    std::vector<int> got0;                                   // 每轮玩家 0 拿到的钱
    int s = first, t = 0;
    while (seenAt[s] < 0) {
        seenAt[s] = t++;
        int claimant = -1, mine = 0;
        for (int seat = 1; seat <= N; ++seat) {
            int p = (s + seat - 1) % N;
            if (claimant < 0 && (strat[p] >> seat & 1)) claimant = p;   // 放弃这轮的钱
            else if (p == 0) mine = PAY[seat];
        }
        got0.push_back(mine);
        s = claimant >= 0 ? claimant : s;
    }
    double sum = 0;
    for (int i = seenAt[s]; i < (int)got0.size(); ++i) sum += got0[i];
    return sum / (got0.size() - seenAt[s]);
}

int main() {
    for (int k = 1; k <= 5; ++k) {
        int strat[N];
        for (int p = 0; p < N; ++p) strat[p] = 1 << k;
        double base = 1e9;
        for (int f = 0; f < N; ++f) base = std::min(base, longRun(strat, f));
        double best = -1;
        for (int m = 0; m < 32; ++m) {                       // 玩家 0 的 32 种策略
            strat[0] = m << 1;
            double worst = 1e9;
            for (int f = 0; f < N; ++f) worst = std::min(worst, longRun(strat, f));
            best = std::max(best, worst);
        }
        std::printf("%d %.6f %.6f\n", k, base, best);
    }
}
