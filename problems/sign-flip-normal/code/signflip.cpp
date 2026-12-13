// Y = XZβ + e 的模拟：比较 OLS 斜率（≈ 0）和 Y² 对 X² 回归给出的 |β|，并检查 μ ≠ 0 时 XZ 的四阶累积量 ≈ −2μ⁴。
// 用法：signflip n beta mu    输出 "ols 斜率" "sq |β|估计" "k4 样本四阶累积量 理论值"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    long n = std::atol(argv[1]);
    double beta = std::atof(argv[2]), mu = std::atof(argv[3]), se = 0.5;
    std::mt19937_64 rng(5);
    std::normal_distribution<double> nx(mu, 1.0), ne(0.0, se);
    std::bernoulli_distribution coin(0.5);
    double sx = 0, sy = 0, sxx = 0, sxy = 0;                 // Y 对 X 的回归
    double sa = 0, sb = 0, saa = 0, sab = 0;                 // Y² 对 X² 的回归
    double w2 = 0, w4 = 0;                                   // W = XZ 的矩
    for (long i = 0; i < n; ++i) {
        double x = nx(rng), z = coin(rng) ? 1.0 : -1.0, w = x * z, y = beta * w + ne(rng);
        sx += x; sy += y; sxx += x * x; sxy += x * y;
        double a = x * x, b = y * y;
        sa += a; sb += b; saa += a * a; sab += a * b;
        w2 += w * w; w4 += w * w * w * w;
    }
    double ols = (sxy - sx * sy / n) / (sxx - sx * sx / n);
    double slope = (sab - sa * sb / n) / (saa - sa * sa / n);
    w2 /= n; w4 /= n;
    std::printf("ols %.4f\nsq %.4f\nk4 %.4f %.4f\n", ols, std::sqrt(std::fmax(slope, 0.0)), w4 - 3 * w2 * w2, -2 * std::pow(mu, 4));
}
