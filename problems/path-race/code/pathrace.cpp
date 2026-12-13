// 两人沿 1..N 前进抢钱的蒙特卡洛模拟。对手先掷。
// 用法：pathrace 对手骰子面数 你的骰子面数 局数 [N]     输出 "me 均值 标准差 opp 均值"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    int dOpp = std::atoi(argv[1]), dMe = std::atoi(argv[2]);
    long games = std::atol(argv[3]);
    int N = argc > 4 ? std::atoi(argv[4]) : 1000;
    std::mt19937_64 rng(12345);
    std::uniform_int_distribution<int> ro(1, dOpp), rm(1, dMe);
    std::vector<char> claimed(N + 1);
    double s = 0, s2 = 0, so = 0;
    for (long g = 0; g < games; ++g) {
        std::fill(claimed.begin(), claimed.end(), 0);
        int po = 0, pm = 0, me = 0, opp = 0;
        while (po <= N || pm <= N) {
            po += ro(rng);                                         // 对手先掷
            if (po <= N && !claimed[po]) { claimed[po] = 1; ++opp; }
            pm += rm(rng);                                         // 再轮到你
            if (pm <= N && !claimed[pm]) { claimed[pm] = 1; ++me; }
        }
        s += me; s2 += double(me) * me; so += opp;
    }
    double m = s / games;
    std::printf("me %.4f %.4f opp %.4f\n", m, std::sqrt(s2 / games - m * m), so / games);
}
