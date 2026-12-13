// 三人抢礼物：对玩家 1 的每个礼物值 v（0, 5, ..., 100），模拟玩家 2“抢”和“自己拿”两种选择的期望。
// 用法：giftsteal 次数      每行输出 "v 抢的期望 拿的期望"
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    long T = argc > 1 ? std::atol(argv[1]) : 200000;
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> U(0.0, 100.0);
    for (int v = 0; v <= 100; v += 5) {
        double steal = 0, draw = 0;
        for (long t = 0; t < T; ++t) {
            double w = U(rng), last = U(rng);              // 剩下两份：玩家 1（或你）拿到的 w，最后一份 last
            // 抢：你拿 v，玩家 1 补拿 w；玩家 3 抢最大的（> 50 时）
            double mine = v;
            if (v >= w && v > 50) mine = last;
            steal += mine;
            // 自己拿：你拿 w，玩家 1 留着 v
            mine = w;
            if (w > v && w > 50) mine = last;
            draw += mine;
        }
        std::printf("%d %.3f %.3f\n", v, steal / T, draw / T);
    }
}
