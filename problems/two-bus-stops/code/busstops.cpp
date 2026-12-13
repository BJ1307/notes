// 两个公交站：模拟“在 B 站等到 tau 小时、没车就去 A 站一直等”的平均等待。
// 用法：busstops tau1 tau2 ...    每个 tau 输出一行 "tau 平均等待（小时）"
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const long M = 2000000;
    for (int a = 1; a < argc; ++a) {
        double tau = std::atof(argv[a]), sum = 0;
        for (long i = 0; i < M; ++i) {
            double R = U(rng) < 0.8 ? 1.0 : 4.0;            // 后验：4/5 是“1 小时日子”
            double b = U(rng) * R;                          // B 站下一辆车的时刻
            if (b <= tau) { sum += b; continue; }            // 在 B 等到车
            double t = 0;                                   // A 站：从 0 开始的更新过程
            do { t += 2 * U(rng); } while (t < tau);          // 第一辆在 tau 之后的 A 车
            sum += t;
        }
        std::printf("%.3f %.5f\n", tau, sum / M);
    }
}
