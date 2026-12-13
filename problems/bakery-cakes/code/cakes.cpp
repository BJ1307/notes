// 面包店蛋糕：还差 r 个合格蛋糕时的最小期望成本 V(r)，以及大订单 X 的第一批该烤几个。
// 每批固定 10 美元，每个蛋糕独立 1/2 成功，多出的合格蛋糕每个罚 30 美元。
// 用法：cakes R X [curve]    输出 V(1) V(2) V(100) best(100)，然后 X 的第一批 n、2X − n、期望成本；
//       加 curve 时再输出“少烤多少个 → 期望成本”的曲线
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

std::vector<double> V;                                   // V[r]：还差 r 个时的最优期望成本
double slope = 0;                                        // r 超出表时用 V(R) + slope·ln(r/R) 外推（只影响极远的尾巴）

double Vat(long r) {
    long R = (long)V.size() - 1;
    if (r <= R) return V[r];
    return V[R] + slope * std::log((double)r / R);
}

double logC(int n, int k) { return std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0); }

// 还差 r 个、这一批烤 n 个，之后按最优做，的期望成本。0 个成功时回到原状态，所以要除以 (1 − 2^{-n})。
double cost(long r, long n) {
    double mu = n / 2.0, sd = std::sqrt((double)n) / 2;
    long lo = std::max(1L, (long)(mu - 10 * sd) - 1), hi = std::min(n, (long)(mu + 10 * sd) + 1);
    double ln2n = n * std::log(2.0), s = 0;
    for (long k = lo; k <= hi; ++k) {
        double p = std::exp(logC(n, k) - ln2n);           // 正好 k 个成功的概率
        double c = k < r ? Vat(r - k) : (k == r ? 0.0 : 30.0 * (k - r));
        s += p * c;
    }
    return (10 + s) / (1 - std::exp(-ln2n));
}

int main(int argc, char** argv) {
    int R = argc > 1 ? std::atoi(argv[1]) : 12000;
    long X = argc > 2 ? std::atol(argv[2]) : 1000000;
    V.assign(R + 1, 0.0);
    std::vector<long> best(R + 1, 0);
    long prev = 1;
    for (int r = 1; r <= R; ++r) {
        long a, b;                                        // 小的 r 全部搜；大的 r 在上一个最优值附近搜
        if (r < 60) { a = 1; b = 2 * r + 6; } else { a = prev + 2 - 8; b = prev + 2 + 8; }
        double bv = 1e300; long bn = a;
        for (long n = a; n <= b; ++n) { double c = cost(r, n); if (c < bv) { bv = c; bn = n; } }
        V[r] = bv; best[r] = bn; prev = bn;
    }
    slope = (V[R] - V[R / 2]) / std::log(2.0);
    std::printf("%.6f %.6f %.6f %ld\n", V[1], V[2], V[100], best[100]);
    if (X > R) {                                          // 大订单的第一批：先粗搜再细搜
        double bv = 1e300; long bn = 0;
        long s = (long)std::sqrt(2.0 * X);
        for (long n = 2 * X - 12 * s; n <= 2 * X; n += 10) { double c = cost(X, n); if (c < bv) { bv = c; bn = n; } }
        for (long n = bn - 10; n <= bn + 10; ++n) { double c = cost(X, n); if (c < bv) { bv = c; bn = n; } }
        std::printf("%ld %ld %.6f\n", bn, 2 * X - bn, bv);
        if (argc > 3)
            for (long d = 2000; d <= 9000; d += 250) std::printf("%ld %.6f\n", d, cost(X, 2 * X - d));
    }
}
