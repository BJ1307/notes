// 买画验货权：模拟 V，比较四种做法的平均收益。
// 用法：paintopt 次数      输出每种做法的平均收益
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    long T = std::atol(argv[1]);
    const double v[4] = {200, 90, 50, 5}, p[4] = {0.1, 0.2, 0.4, 0.3};
    std::mt19937_64 rng(11);
    std::discrete_distribution<int> draw(p, p + 4);
    const double b = 9.5;                                 // 天真买家的出价 = E[V] − 50
    double blind = 0, look = 0, naive = 0, sold_v = 0;
    long sold = 0;
    for (long t = 0; t < T; ++t) {
        double V = v[draw(rng)];
        blind += V - 50;                                  // 不看直接买
        double keep = V > 50 ? V - 50 : 0;                // 看了再决定
        look += keep;
        if (keep < b) { naive += b; sold_v += V; ++sold; } // 卖给天真买家：只卖差的
        else naive += keep;
    }
    std::printf("不看直接买 %.3f\n看了再买 %.3f\n再卖给天真买家 %.3f\n买家拿到的画平均值 %.3f（低于 50）\n",
                blind / T, look / T, naive / T, sold_v / sold);
}
