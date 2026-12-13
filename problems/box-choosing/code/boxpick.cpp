// 多人选箱子①：其他 44 人按给定概率选 1–5 号，你固定选 k，模拟你的期望收益（应该对 5 个号码都差不多）。
// 用法：boxpick 次数 p1 p2 p3 p4 p5      每行 "k 期望"
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    if (argc < 7) return 1;
    long T = std::atol(argv[1]);
    double p[5];
    for (int i = 0; i < 5; ++i) p[i] = std::atof(argv[2 + i]);
    std::mt19937_64 rng(13);
    std::discrete_distribution<int> pick(p, p + 5);
    std::uniform_real_distribution<double> U(0, 1);
    for (int k = 0; k < 5; ++k) {
        double sum = 0;
        for (long t = 0; t < T; ++t) {
            int same = 0;
            for (int j = 0; j < 44; ++j) same += pick(rng) == k;   // 有几个人和你选同一号
            if (U(rng) * (same + 1) < 1.0) sum += k + 1;          // 随机给其中一人：你拿到的概率 1/(same+1)
        }
        std::printf("%d %.4f\n", k + 1, sum / T);
    }
}
