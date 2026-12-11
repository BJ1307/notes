// 第 99 题：抽数游戏的模拟和骰子版的精确动态规划（C++17，只用标准库）。
// 用法：stopgame sim <rule> <t> <n>     rule = zero | new | keep，按门槛 t 玩 n 局 U(0,1) 的游戏
//       stopgame dice <rule> <faces>    骰子版：逆推出每个点数的最优期望和整局期望
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t s_state = 20261211;
static double unif() {                              // splitmix64 → (0, 1)
    uint64_t z = (s_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return ((z ^ (z >> 31)) >> 11) * 0x1.0p-53 + 0x1.0p-54;
}

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    const char* rule = argv[2];
    const bool zero = std::strcmp(rule, "zero") == 0, keep = std::strcmp(rule, "keep") == 0;
    if (std::strcmp(argv[1], "sim") == 0) {
        const double t = std::atof(argv[3]);
        const long n = std::atol(argv[4]);
        double sum = 0, sum2 = 0, draws = 0;
        long ended = 0;
        for (long i = 0; i < n; ++i) {
            double x = unif(), pay;
            ++draws;
            for (;;) {
                if (x >= t) { pay = x; break; }                // 够大：拿走
                const double y = unif();                       // 重抽
                ++draws;
                if (y > x) { x = y; continue; }                // 更大：继续选
                pay = zero ? 0.0 : (keep ? x : y);             // 更小：结束
                ++ended;
                break;
            }
            sum += pay; sum2 += pay * pay;
        }
        const double m = sum / n, se = std::sqrt((sum2 / n - m * m) / n);
        std::printf("mean %.6f se %.6f ended %.6f draws %.6f\n", m, se, double(ended) / n, draws / n);
        return 0;
    }
    // 骰子：V(x) = max(x, Σ_{y ≤ x} 结束收益/f + Σ_{y > x} V(y)/f)，从大点数往小逆推
    const int f = std::atoi(argv[3]);
    std::vector<double> V(f + 1), C(f + 1);
    for (int x = f; x >= 1; --x) {
        double c = 0;
        for (int y = 1; y <= x; ++y) c += zero ? 0.0 : (keep ? x : y);
        for (int y = x + 1; y <= f; ++y) c += V[y];        // 比 x 大的点数已经算好
        C[x] = c / f;
        V[x] = std::fmax(double(x), C[x]);
    }
    double g = 0;
    for (int x = 1; x <= f; ++x) {
        g += V[x] / f;
        std::printf("x %d take %d regen %.6f value %.6f %s\n", x, x, C[x], V[x], x >= C[x] ? "take" : "regen");
    }
    std::printf("game %.6f\n", g);
    return 0;
}
