// 蛇梯棋：从每一格出发还要掷几次（值迭代），再模拟“只和随机机器人 A 做”的盈亏。
// 用法：./snakes N 起点:终点 ...      例如 ./snakes 100 26:79 84:31
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    int N = argc > 1 ? std::atoi(argv[1]) : 100;
    std::map<int, int> jump;
    for (int i = 2; i < argc; ++i) {
        int a, b;
        if (std::sscanf(argv[i], "%d:%d", &a, &b) == 2) jump[a] = b;
    }
    auto step = [&](int s, int k) {              // 从 s 掷出 k 到哪一格；>= N 表示结束
        int t = s + k;
        if (t >= N) return N;
        auto it = jump.find(t);
        return it == jump.end() ? t : it->second;
    };

    // 值迭代：E[s] = 1 + (1/6) Σ E[step(s, k)]，E[N] = 0。有蛇会绕回去，所以反复迭代到不再变化
    std::vector<double> E(N + 1, 0.0);
    for (int it = 0; it < 100000; ++it) {
        double diff = 0;
        for (int s = N - 1; s >= 1; --s) {
            if (jump.count(s)) continue;
            double v = 1;
            for (int k = 1; k <= 6; ++k) v += E[step(s, k)] / 6;
            diff = std::max(diff, std::fabs(v - E[s]));
            E[s] = v;
        }
        if (diff < 1e-13) break;
    }

    // 只和 A 做：每次 1.5 wide、中心 = 公平价，A 随机买卖 1 份；结束时按真实次数结算
    std::mt19937_64 rng(12345);
    std::uniform_int_distribution<int> die(1, 6);
    std::bernoulli_distribution coin(0.5);
    const int games = 200000;
    double sum = 0, sum2 = 0, sumT = 0;
    for (int g = 0; g < games; ++g) {
        int s = 1, t = 0, inv = 0;
        double cash = 0;
        while (s < N) {
            double V = t + E[s];
            if (coin(rng)) { cash += V + 0.75; --inv; } else { cash -= V - 0.75; ++inv; }
            s = step(s, die(rng));
            ++t;
        }
        double pnl = cash + inv * t;
        sum += pnl; sum2 += pnl * pnl; sumT += t;
    }
    double m = sum / games;
    std::printf("ET %.6f\nsimT %.4f\npnl %.4f\nsd %.4f\n", E[1], sumT / games, m, std::sqrt(sum2 / games - m * m));
    return 0;
}
