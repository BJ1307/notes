// 第 329 题：不用任何库，从零写最小二乘。
// 生成和 Python 同一个模型的模拟数据，做 one-hot（每个类别变量去掉基准类），
// 用正规方程 (XᵀX)β = Xᵀy + 高斯消元求 β，再算 R² 和 corr(ŷ, y)²。
// 用法：cs_olscase 样本量
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using Mat = std::vector<std::vector<double>>;

// 高斯消元（部分选主元）解 A x = b，A 是 k×k
std::vector<double> solve(Mat A, std::vector<double> b) {
    int k = (int)b.size();
    for (int c = 0; c < k; ++c) {
        int piv = c;
        for (int r = c + 1; r < k; ++r)
            if (std::fabs(A[r][c]) > std::fabs(A[piv][c])) piv = r;   // 选这一列绝对值最大的行
        std::swap(A[c], A[piv]); std::swap(b[c], b[piv]);
        for (int r = c + 1; r < k; ++r) {
            double f = A[r][c] / A[c][c];
            for (int j = c; j < k; ++j) A[r][j] -= f * A[c][j];       // 消去下面各行的第 c 列
            b[r] -= f * b[c];
        }
    }
    std::vector<double> x(k);
    for (int r = k - 1; r >= 0; --r) {                                 // 回代
        double s = b[r];
        for (int j = r + 1; j < k; ++j) s -= A[r][j] * x[j];
        x[r] = s / A[r][r];
    }
    return x;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 3000;
    std::mt19937_64 rng(1);
    std::normal_distribution<double> N01(0, 1);
    std::uniform_int_distribution<int> c4(0, 3);
    std::uniform_real_distribution<double> U(0, 1);
    const double e4[4] = {0, 0.4, -0.3, 0.8}, e5[3] = {0, 0.2, 0.5}, sd5[3] = {1.3, 1.5, 2.0};
    const int K = 10;                    // const, x1, x2, x3, x1², B, C, D, mid, high
    Mat X(n, std::vector<double>(K)); std::vector<double> y(n);
    for (int i = 0; i < n; ++i) {
        double x1 = N01(rng), x2 = N01(rng), x3 = 0.5 * x1 + std::sqrt(0.75) * N01(rng);
        int a = c4(rng); double u = U(rng); int b = u < 0.5 ? 0 : (u < 0.8 ? 1 : 2);
        y[i] = 0.5 * x1 + 0.3 * x2 + 0.3 * x1 * x1 + e4[a] + e5[b] + sd5[b] * N01(rng);
        X[i] = {1, x1, x2, x3, x1 * x1, double(a == 1), double(a == 2), double(a == 3), double(b == 1), double(b == 2)};
    }
    Mat A(K, std::vector<double>(K, 0)); std::vector<double> rhs(K, 0);
    for (int i = 0; i < n; ++i)                                       // 累加 XᵀX 和 Xᵀy
        for (int p = 0; p < K; ++p) {
            rhs[p] += X[i][p] * y[i];
            for (int q = 0; q < K; ++q) A[p][q] += X[i][p] * X[i][q];
        }
    std::vector<double> beta = solve(A, rhs);
    double ybar = 0; for (double v : y) ybar += v; ybar /= n;
    double ssr = 0, sst = 0, sy = 0, sh = 0, syy = 0, shh = 0, syh = 0;
    for (int i = 0; i < n; ++i) {
        double h = 0; for (int p = 0; p < K; ++p) h += X[i][p] * beta[p];
        ssr += (y[i] - h) * (y[i] - h); sst += (y[i] - ybar) * (y[i] - ybar);
        sy += y[i]; sh += h; syy += y[i] * y[i]; shh += h * h; syh += y[i] * h;
    }
    double cov = syh / n - sy * sh / n / n, vy = syy / n - sy * sy / n / n, vh = shh / n - sh * sh / n / n;
    const char* name[K] = {"const", "x1", "x2", "x3", "x1^2", "x4_B", "x4_C", "x4_D", "x5_mid", "x5_high"};
    for (int p = 0; p < K; ++p) std::printf("%-8s %7.3f\n", name[p], beta[p]);
    std::printf("R2 = %.4f   corr^2 = %.4f\n", 1 - ssr / sst, cov * cov / (vy * vh));
}
