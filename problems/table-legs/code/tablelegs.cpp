// 圆桌三条腿：模拟圆周上、圆盘内随机取三点，三角形包含圆心的频率。
// 用法：tablelegs 次数     输出 "circle p disk p"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

static bool contains(double a[3]) {                       // 三个方向角，排序后看最大间隔
    std::sort(a, a + 3);
    double g = std::max({a[1] - a[0], a[2] - a[1], a[0] + 2 * M_PI - a[2]});
    return g < M_PI;
}

int main(int argc, char** argv) {
    long T = argc > 1 ? std::atol(argv[1]) : 1000000;
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> U(0, 1);
    long hc = 0, hd = 0;
    for (long t = 0; t < T; ++t) {
        double a[3], b[3];
        for (int i = 0; i < 3; ++i) a[i] = 2 * M_PI * U(rng);
        for (int i = 0; i < 3; ++i) {                     // 圆盘内均匀：先取点，方向就是 atan2
            double r = std::sqrt(U(rng)), th = 2 * M_PI * U(rng);
            b[i] = std::atan2(r * std::sin(th), r * std::cos(th));
        }
        hc += contains(a); hd += contains(b);
    }
    std::printf("circle %.5f disk %.5f\n", double(hc) / T, double(hd) / T);
}
