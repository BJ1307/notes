// 第 27 题：用一个 OLS 求解器（Householder QR 分解）做岭回归，并和正规方程的公式对照（C++ 版，和 ridge.py 一致）。
// 输入：n p λ，然后 n 行，每行 p 个特征 x 和一个 y。
// 输出三行：截距 + 系数（增广数据 + QR，截距不惩罚）；截距 + 系数（先中心化，再解 (XᵀX + λI)β = Xᵀy）；增广后 OLS 的残差平方和。
#include <cmath>
#include <cstdio>
#include <vector>
using namespace std;
using Vec = vector<double>;
using Mat = vector<Vec>;

// OLS 求解器：min ‖b − A x‖²，A 是 m×k（m ≥ k，列满秩）。
// Householder QR：依次用一个"镜面反射" H = I − 2vvᵀ/(vᵀv) 把第 j 列对角线以下的元素变成 0，
// 同样的反射也作用在 b 上；最后得到上三角 R 和 Qᵀb，回代解 R x = (Qᵀb) 的前 k 个分量。
// 正交变换不改变向量长度，所以残差平方和 = (Qᵀb) 后 m − k 个分量的平方和。
Vec qr_solve(Mat A, Vec b, double* rss) {
    int m = (int)A.size(), k = (int)A[0].size();
    for (int j = 0; j < k; ++j) {
        double norm = 0;
        for (int i = j; i < m; ++i) norm += A[i][j] * A[i][j];
        norm = sqrt(norm);                                     // 第 j 列从对角线往下这一段的长度
        double alpha = A[j][j] > 0 ? -norm : norm;             // 反射后对角线上的值；符号和原值相反，避免相减抵消
        Vec v(m, 0.0);
        for (int i = j; i < m; ++i) v[i] = A[i][j];
        v[j] -= alpha;                                         // v = x − α·e_j
        double vv = 0;
        for (int i = j; i < m; ++i) vv += v[i] * v[i];
        if (vv == 0) continue;                                 // 这一列已经是想要的形状
        for (int c = j; c < k; ++c) {                          // 把反射作用到第 j..k−1 列
            double s = 0;
            for (int i = j; i < m; ++i) s += v[i] * A[i][c];
            s = 2 * s / vv;
            for (int i = j; i < m; ++i) A[i][c] -= s * v[i];
        }
        double s = 0;                                          // 同样作用到 b
        for (int i = j; i < m; ++i) s += v[i] * b[i];
        s = 2 * s / vv;
        for (int i = j; i < m; ++i) b[i] -= s * v[i];
    }
    Vec x(k);
    for (int i = k - 1; i >= 0; --i) {                         // 回代：R 是上三角
        double s = b[i];
        for (int c = i + 1; c < k; ++c) s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
    double r = 0;
    for (int i = k; i < m; ++i) r += b[i] * b[i];              // 残差平方和
    *rss = r;
    return x;
}

// 解 k×k 方程组 M x = r（高斯消元 + 部分选主元），用来算教科书公式
Vec gauss(Mat M, Vec r) {
    int k = (int)M.size();
    for (int c = 0; c < k; ++c) {
        int piv = c;
        for (int i = c + 1; i < k; ++i) if (fabs(M[i][c]) > fabs(M[piv][c])) piv = i;
        swap(M[c], M[piv]); swap(r[c], r[piv]);
        for (int i = c + 1; i < k; ++i) {
            double f = M[i][c] / M[c][c];
            for (int j = c; j < k; ++j) M[i][j] -= f * M[c][j];
            r[i] -= f * r[c];
        }
    }
    Vec x(k);
    for (int i = k - 1; i >= 0; --i) {
        double s = r[i];
        for (int j = i + 1; j < k; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return x;
}

int main() {
    int n, p; double lam;
    if (scanf("%d %d %lf", &n, &p, &lam) != 3) return 1;
    Mat X(n, Vec(p)); Vec y(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < p; ++j) if (scanf("%lf", &X[i][j]) != 1) return 1;
        if (scanf("%lf", &y[i]) != 1) return 1;
    }

    // 1) 增广数据：第 0 列是截距（全 1），下面再加 p 行：截距列填 0（不惩罚），第 j 个特征列填 √λ，y 填 0
    Mat A(n + p, Vec(p + 1, 0.0)); Vec b(n + p, 0.0);
    for (int i = 0; i < n; ++i) {
        A[i][0] = 1.0;
        for (int j = 0; j < p; ++j) A[i][j + 1] = X[i][j];
        b[i] = y[i];
    }
    for (int j = 0; j < p; ++j) A[n + j][j + 1] = sqrt(lam);   // 第 j 行"假数据"：√λ·β_j 应该等于 0
    double rss;
    Vec beta = qr_solve(A, b, &rss);
    for (int j = 0; j <= p; ++j) printf("%.12g%c", beta[j], j < p ? ' ' : '\n');

    // 2) 教科书公式：先中心化，再解 (XᵀX + λI)β = Xᵀy，截距 = ȳ − x̄ᵀβ
    Vec xm(p, 0.0); double ym = 0;
    for (int i = 0; i < n; ++i) { ym += y[i]; for (int j = 0; j < p; ++j) xm[j] += X[i][j]; }
    ym /= n; for (auto& v : xm) v /= n;
    Mat M(p, Vec(p, 0.0)); Vec r(p, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < p; ++j) {
            double xij = X[i][j] - xm[j];
            r[j] += xij * (y[i] - ym);
            for (int c = 0; c < p; ++c) M[j][c] += xij * (X[i][c] - xm[c]);
        }
    for (int j = 0; j < p; ++j) M[j][j] += lam;
    Vec bc = gauss(M, r);
    double b0 = ym;
    for (int j = 0; j < p; ++j) b0 -= xm[j] * bc[j];
    printf("%.12g", b0);
    for (int j = 0; j < p; ++j) printf(" %.12g", bc[j]);
    printf("\n%.12g\n", rss);                                  // 增广 OLS 的残差平方和 = 岭回归的目标函数值
    return 0;
}
