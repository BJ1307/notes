// 正式经营的每日决策：给定拟合好的一类顾客（比例、人数、质量门槛和最高价格的正态参数）和当天原料价格，
// 在 (质量, 价格) 网格上最大化 (价格 − 成本) × 预测需求，再按“卖完的概率 = 成本 / 价格”定烤的数量。
// 用法：./offer 面粉占比 黄油占比 糖占比 人数 门槛均值 门槛标准差 最高价均值 最高价标准差 面粉价 黄油价 糖价 周末倍数 离散度
#include <cmath>
#include <cstdio>
#include <cstdlib>

static double Phi(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }

// 标准正态分布的分位数（二分法，精度足够）
static double PhiInv(double q) {
    double lo = -10, hi = 10;
    for (int i = 0; i < 200; ++i) { double mid = (lo + hi) / 2; (Phi(mid) < q ? lo : hi) = mid; }
    return (lo + hi) / 2;
}

int main(int argc, char** argv) {
    if (argc < 14) { std::fprintf(stderr, "需要 13 个参数\n"); return 1; }
    double r[3], c[3];
    for (int i = 0; i < 3; ++i) r[i] = std::atof(argv[1 + i]);
    double level = std::atof(argv[4]), tmu = std::atof(argv[5]), tsd = std::atof(argv[6]);
    double wmu = std::atof(argv[7]), wsd = std::atof(argv[8]);
    for (int i = 0; i < 3; ++i) c[i] = std::atof(argv[9 + i]);
    double wf = std::atof(argv[12]), disp = std::atof(argv[13]);
    double cpg = r[0] * c[0] + r[1] * c[1] + r[2] * c[2];        // 每克的原料成本

    double best = -1e18, bm = 0, bp = 0, blam = 0;
    for (int i = 0; i <= 90; ++i) {                               // 质量 50, 51, ..., 140 克
        double m = 50 + i;
        for (int j = 0; j < 150; ++j) {                           // 价格 0.50, 0.55, ..., 7.95
            double p = 0.5 + 0.05 * j;
            double lam = level * wf * Phi((m - tmu) / tsd) * (1 - Phi((p - wmu) / wsd));
            double v = (p - m * cpg) * lam;
            if (v > best) { best = v; bm = m; bp = p; blam = lam; }
        }
    }
    double unit = bm * cpg;
    long n = 0;
    if (bp > unit && blam > 0) n = (long)std::ceil(blam + PhiInv(1 - unit / bp) * std::sqrt(disp * blam));
    std::printf("mass %.0f\nprice %.2f\nlam %.4f\nprofit %.4f\nn %ld\n", bm, bp, blam, best, n);
    return 0;
}
