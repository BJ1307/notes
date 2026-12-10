// 第 23 题：市场 beta 和行业 beta 的几种估计方法（C++ 版，和 betas.py 一致）。
// 输入（标准输入）：若干组数据，每组：T，然后 T 个个股收益 r、T 个市场收益 m、T 个行业指数收益 ind。
// 输出：每组一行：OLS  Blume  EWMA(半衰期 90)  截断(Welch)  截断+衰减  Dimson(1 阶)  正交化后的市场 beta  行业 beta  β的标准误
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>
using namespace std;
using Vec = vector<double>;

// 带权最小二乘：解正规方程 (XᵀWX) b = XᵀWy。X 按列给出（X[j] 是第 j 个解释变量，第 0 列应全为 1）。
// 列数很少（最多 4 列），用部分选主元的高斯消元就够了。
Vec wls(const Vec& y, const vector<Vec>& X, const Vec* w = nullptr) {
    int k = X.size(), T = y.size();
    vector<Vec> A(k, Vec(k + 1, 0.0));                 // 增广矩阵 [XᵀWX | XᵀWy]
    for (int t = 0; t < T; ++t) {
        double wt = w ? (*w)[t] : 1.0;
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j) A[i][j] += wt * X[i][t] * X[j][t];
            A[i][k] += wt * X[i][t] * y[t];
        }
    }
    for (int c = 0; c < k; ++c) {                      // 高斯消元
        int p = c;
        for (int r = c + 1; r < k; ++r) if (fabs(A[r][c]) > fabs(A[p][c])) p = r;   // 选这一列绝对值最大的行当主元，减少舍入误差
        swap(A[c], A[p]);
        for (int r = 0; r < k; ++r) {
            if (r == c) continue;
            double f = A[r][c] / A[c][c];
            for (int j = c; j <= k; ++j) A[r][j] -= f * A[c][j];       // 把第 c 列的其他行消成 0
        }
    }
    Vec b(k);
    for (int i = 0; i < k; ++i) b[i] = A[i][k] / A[i][i];
    return b;
}

Vec ones(int T) { return Vec(T, 1.0); }

// 市场模型 r = a + β m 的 β
double ols_beta(const Vec& r, const Vec& m) { return wls(r, {ones(r.size()), m})[1]; }

// β 的标准误 = 残差标准差 / (m 的离差平方和的平方根)
double beta_se(const Vec& r, const Vec& m) {
    int T = r.size();
    Vec b = wls(r, {ones(T), m});
    double sse = 0, mm = 0, mbar = 0;
    for (double x : m) mbar += x;
    mbar /= T;
    for (int t = 0; t < T; ++t) {
        double e = r[t] - b[0] - b[1] * m[t];
        sse += e * e;
        mm += (m[t] - mbar) * (m[t] - mbar);
    }
    return sqrt(sse / (T - 2) / mm);
}

double blume(double b) { return 0.67 * b + 0.33; }

double vasicek(double b, double se, double prior_mean, double prior_var) {
    double w = prior_var / (prior_var + se * se);      // 估计误差越大，越往先验拉
    return w * b + (1 - w) * prior_mean;
}

// 指数加权：权重 0.5^(距今天数/半衰期)，最后一天距今 0 天
double ewma_beta(const Vec& r, const Vec& m, double halflife = 90) {
    int T = r.size();
    Vec w(T);
    for (int t = 0; t < T; ++t) w[t] = pow(0.5, (T - 1 - t) / halflife);
    return wls(r, {ones(T), m}, &w)[1];
}

// Welch 的截断：个股收益夹在 lo·m 和 hi·m 之间；decay > 0 时再按 exp(−decay·距今天数) 加权
double slope_winsorized_beta(const Vec& r, const Vec& m, double decay = 0, double lo = -2, double hi = 4) {
    int T = r.size();
    Vec rw(T), w(T);
    for (int t = 0; t < T; ++t) {
        double a = lo * m[t], b = hi * m[t];
        double L = fmin(a, b), U = fmax(a, b);         // m < 0 时上下界对调
        rw[t] = fmin(fmax(r[t], L), U);
        w[t] = exp(-decay * (T - 1 - t));
    }
    return wls(rw, {ones(T), m}, decay > 0 ? &w : nullptr)[1];
}

// Dimson：r_t 对 m_{t-1}, m_t, m_{t+1} 回归，三个斜率相加
double dimson_beta(const Vec& r, const Vec& m) {
    int T = r.size(), n = T - 2;
    Vec y(r.begin() + 1, r.end() - 1), lag(m.begin(), m.end() - 2), now(m.begin() + 1, m.end() - 1), lead(m.begin() + 2, m.end());
    Vec b = wls(y, {ones(n), lag, now, lead});
    return b[1] + b[2] + b[3];
}

// 正交化：先把行业指数对市场回归取残差 u，再让 r 对 [m, u] 回归，返回 (市场 beta, 行业 beta)
pair<double, double> industry_betas(const Vec& r, const Vec& m, const Vec& ind) {
    int T = r.size();
    Vec c = wls(ind, {ones(T), m});
    Vec u(T);
    for (int t = 0; t < T; ++t) u[t] = ind[t] - (c[0] + c[1] * m[t]);
    Vec b = wls(r, {ones(T), m, u});
    return {b[1], b[2]};
}

int main() {
    int T;
    while (scanf("%d", &T) == 1) {
        Vec r(T), m(T), ind(T);
        for (auto* v : {&r, &m, &ind})
            for (auto& x : *v) if (scanf("%lf", &x) != 1) return 1;
        double b = ols_beta(r, m);
        auto [bm, bi] = industry_betas(r, m, ind);
        printf("%.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g\n", b, blume(b), ewma_beta(r, m),
               slope_winsorized_beta(r, m), slope_winsorized_beta(r, m, 2.0 / 252), dimson_beta(r, m), bm, bi, beta_se(r, m));
    }
    return 0;
}
