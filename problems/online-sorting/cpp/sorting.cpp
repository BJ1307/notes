// n 个空格放 U(0,1) 的数：用递推 P_n = ∫ max_k C(n−1,k−1) x^{k−1}(1−x)^{n−k} P_{k−1} P_{n−k} dx 数值积分（梯形法）。
// 输出 n、P_n、n² P_n。用法：./sorting NMAX GRID
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    int nmax = argc > 1 ? std::atoi(argv[1]) : 12, grid = argc > 2 ? std::atoi(argv[2]) : 200001;
    std::vector<double> P(nmax + 1, 1.0);
    std::vector<std::vector<double>> C(nmax + 1, std::vector<double>(nmax + 1, 0));
    for (int i = 0; i <= nmax; ++i) { C[i][0] = 1; for (int j = 1; j <= i; ++j) C[i][j] = C[i - 1][j - 1] + (j <= i - 1 ? C[i - 1][j] : 0); }
    for (int n = 2; n <= nmax; ++n) {
        double h = 1.0 / (grid - 1), tot = 0;
        for (int g = 0; g < grid; ++g) {
            double x = g * h, best = 0;
            for (int k = 1; k <= n; ++k)
                best = std::max(best, C[n - 1][k - 1] * std::pow(x, k - 1) * std::pow(1 - x, n - k) * P[k - 1] * P[n - k]);
            tot += (g == 0 || g == grid - 1 ? 0.5 : 1.0) * best;
        }
        P[n] = tot * h;
    }
    for (int n = 1; n <= nmax; ++n) std::printf("%d %.10f %.6f\n", n, P[n], n * n * P[n]);
    return 0;
}
