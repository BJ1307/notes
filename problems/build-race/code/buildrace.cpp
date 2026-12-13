// 盖楼/招人/拆楼：从 X =（你 0 层 15 人，对手 0 层 15 人）开始、没有期限。
// 你每天以 eps 招募、1 − eps 盖楼；对手每天以 q 拆楼、1 − q 招募。模拟你赢和平局的频率。
// 用法：buildrace eps q 次数        输出 "q 赢 平 公式"
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    double eps = std::atof(argv[1]), q = std::atof(argv[2]);
    long T = std::atol(argv[3]);
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> U(0, 1);
    long win = 0, draw = 0;
    for (long t = 0; t < T; ++t) {
        for (long day = 0; day < 1000000; ++day) {       // 上限只是防止死循环
            bool build = U(rng) >= eps;                   // 你：盖楼？（否则招募）
            bool destroy = U(rng) < q;                    // 对手：拆楼？（否则招募）
            if (build && destroy) continue;               // 你盖的 15 层被拆，回到 X
            if (!build && !destroy) { ++draw; break; }    // 双方都到 20 人：平局
            ++win; break;                                 // 盖楼没被拆，或招募时对手在拆：你必胜
        }
    }
    double formula = 1 - eps * (1 - q) / (1 - (1 - eps) * q);
    std::printf("%.2f %.4f %.4f %.4f\n", q, double(win) / T, double(draw) / T, formula);
}
