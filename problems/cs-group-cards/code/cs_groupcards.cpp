// 第 328 题：模拟 8 人各拿 2 张（1..100）、按概率 p 弃小牌后，留下的 8 张之和；再核对第 4 轮的条件期望。
// 用法：cs_groupcards p 次数
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    double p = std::atof(argv[1]);
    long T = std::atol(argv[2]);
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<int> deck(100);
    std::iota(deck.begin(), deck.end(), 1);            // 牌 1..100
    double s1 = 0, s2 = 0;
    long nlow = 0; double keep_given_d34 = 0; long cnt34 = 0;
    for (long t = 0; t < T; ++t) {
        for (int i = 0; i < 16; ++i) {                 // 部分洗牌：只要前 16 张
            std::uniform_int_distribution<int> pick(i, 99);
            std::swap(deck[i], deck[pick(rng)]);
        }
        int sum = 0;
        for (int k = 0; k < 8; ++k) {
            int a = deck[2 * k], b = deck[2 * k + 1];
            int hi = std::max(a, b), lo = std::min(a, b);
            bool discard_low = U(rng) < p;              // 以概率 p 弃小牌
            int keep = discard_low ? hi : lo, dis = discard_low ? lo : hi;
            sum += keep;
            if (discard_low) ++nlow;
            if (discard_low && dis == 34) { keep_given_d34 += keep; ++cnt34; }  // 弃小牌且弃牌是 34
        }
        s1 += sum; s2 += double(sum) * sum;
    }
    double m = s1 / T;
    std::printf("p=%.3f  和的均值 %.1f  标准差 %.1f  弃小牌比例 %.3f\n", p, m, std::sqrt(s2 / T - m * m), double(nlow) / (8.0 * T));
    if (cnt34) std::printf("弃小牌且弃 34 时留牌均值 %.1f（理论 (34+101)/2 = 67.5）\n", keep_given_d34 / cnt34);
}
