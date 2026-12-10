// 第 6、7 题的线性代数写法（C++ 版，和 mv_linalg.py 一致）。
// 输入（标准输入）：n，然后 n 个期望收益 μ，然后 n×n 协方差矩阵 Σ（按行），然后 rf 和 λ。
// 输出四行：最小方差权重 + 最小方差；切点组合权重 + 最大 Sharpe；均值-方差权重 + 现金；切点组合的风险贡献。
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>
using namespace std;
using Vec = vector<double>;
using Mat = vector<Vec>;

// 解线性方程组 A x = b：高斯消元 + 部分选主元。
// 思路和手算一样：用第 k 行把下面各行第 k 列消成 0，得到上三角矩阵，再从最后一行往回代。
Vec solve(Mat A, Vec b) {
    int n = (int)A.size();
    for (int k = 0; k < n; ++k) {
        int p = k;                                         // 在第 k 列里找绝对值最大的元素当主元，减小舍入误差
        for (int i = k + 1; i < n; ++i) if (fabs(A[i][k]) > fabs(A[p][k])) p = i;
        swap(A[k], A[p]); swap(b[k], b[p]);                // 把主元所在的行换到第 k 行
        for (int i = k + 1; i < n; ++i) {                  // 消去第 k 行以下的第 k 列
            double f = A[i][k] / A[k][k];                  // 第 i 行要减去 f 倍的第 k 行
            for (int j = k; j < n; ++j) A[i][j] -= f * A[k][j];
            b[i] -= f * b[k];
        }
    }
    Vec x(n);
    for (int i = n - 1; i >= 0; --i) {                     // 回代：从最后一个未知数往前解
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[i][j] * x[j];
        x[i] = s / A[i][i];
    }
    return x;
}

double dot(const Vec& a, const Vec& b) {                   // 内积 aᵀb
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

Vec matvec(const Mat& A, const Vec& x) {                   // 矩阵乘向量 A x
    Vec y(A.size(), 0.0);
    for (size_t i = 0; i < A.size(); ++i) y[i] = dot(A[i], x);
    return y;
}

double total(const Vec& v) {                               // 1ᵀv：所有元素之和
    double s = 0;
    for (double x : v) s += x;
    return s;
}

int main() {
    int n;
    if (scanf("%d", &n) != 1) return 1;
    Vec mu(n);
    Mat S(n, Vec(n));
    for (auto& x : mu) if (scanf("%lf", &x) != 1) return 1;
    for (auto& row : S) for (auto& x : row) if (scanf("%lf", &x) != 1) return 1;
    double rf, lam;
    if (scanf("%lf %lf", &rf, &lam) != 2) return 1;

    // 1) 最小方差：z = Σ⁻¹1，w = z / (1ᵀz)，最小方差 = 1 / (1ᵀz)
    Vec z1 = solve(S, Vec(n, 1.0));
    double s1 = total(z1);
    for (int i = 0; i < n; ++i) printf("%.12g ", z1[i] / s1);
    printf("%.12g\n", 1.0 / s1);

    // 2) 最大 Sharpe：m = μ − rf，z = Σ⁻¹m，w = z / (1ᵀz)，最大 Sharpe = √(mᵀz)
    Vec m(n);
    for (int i = 0; i < n; ++i) m[i] = mu[i] - rf;
    Vec z = solve(S, m);
    double sz = total(z);
    Vec wt(n);
    for (int i = 0; i < n; ++i) { wt[i] = z[i] / sz; printf("%.12g ", wt[i]); }
    printf("%.12g\n", sqrt(dot(m, z)));

    // 3) 均值-方差效用：w = Σ⁻¹m / λ，现金 = 1 − 1ᵀw
    for (int i = 0; i < n; ++i) printf("%.12g ", z[i] / lam);
    printf("%.12g\n", 1.0 - sz / lam);

    // 4) 切点组合的风险贡献 RC_i = w_i·(Σw)_i
    Vec Sw = matvec(S, wt);
    for (int i = 0; i < n; ++i) printf("%.12g%c", wt[i] * Sw[i], i + 1 < n ? ' ' : '\n');
    return 0;
}
