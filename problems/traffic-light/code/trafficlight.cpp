// 红绿灯：模拟随机时刻转弯、30 秒后到路口，按看到的颜色统计停车概率和平均等待。
// 用法：trafficlight 次数      输出 "颜色 停车概率 平均等待(分钟)"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    long T = argc > 1 ? std::atol(argv[1]) : 1000000;
    const double g = 3, r = 1, d = 0.5;
    std::mt19937_64 rng(2);
    std::uniform_real_distribution<double> U(0, g + r);
    long n[2] = {0, 0}, stops[2] = {0, 0};
    double wait[2] = {0, 0};
    for (long i = 0; i < T; ++i) {
        double t = U(rng);
        int c = t < g ? 0 : 1;                               // 0 绿，1 红
        double a = std::fmod(t + d, g + r);                  // 到路口时的相位
        double w = a >= g ? g + r - a : 0.0;
        ++n[c]; stops[c] += w > 0; wait[c] += w;
    }
    std::printf("green %.4f %.4f\nred %.4f %.4f\n", double(stops[0]) / n[0], wait[0] / n[0], double(stops[1]) / n[1], wait[1] / n[1]);
}
